"""
Chatbot Conversation Classification Script - Experiment Runner
- Reconstructs multi-turn conversations from CSV message turns
- Runs multiple local Ollama models for multiple iterations
- Supports checkpointing and resume
- Produces CSV per run and Excel summaries/comparison outputs
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import ollama
import pandas as pd
from tqdm import tqdm

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("conversation_analysis.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


TARGET_INPUT_FILES = [
    "Cleaned_Gesprekken_Efa.csv",
    "Cleaned_Gesprekken_Robin.csv",
]


@dataclass
class ExperimentConfig:
    data_path: Path
    output_root: Path
    models: List[str]
    iterations: int
    temperature: float
    checkpoint_every: int
    resume: bool
    workers: int
    system_prompt_path: Path
    examples_prompt_path: Optional[Path]


class PromptLoader:
    """Loads prompt files once and exposes assembled prompt with hash metadata."""

    def __init__(self, system_prompt_path: Path, examples_prompt_path: Optional[Path]):
        self.system_prompt_path = system_prompt_path
        self.examples_prompt_path = examples_prompt_path

        self.system_prompt = self._read_text(system_prompt_path)
        self.examples_prompt = ""
        if examples_prompt_path is not None and examples_prompt_path.exists():
            self.examples_prompt = self._read_text(examples_prompt_path)

        if self.examples_prompt:
            self.full_system_prompt = (
                f"{self.system_prompt.strip()}\n\n"
                f"AANVULLENDE VOORBEELDEN:\n{self.examples_prompt.strip()}"
            )
        else:
            self.full_system_prompt = self.system_prompt

        self.prompt_hash = hashlib.sha256(
            self.full_system_prompt.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _read_text(path: Path) -> str:
        return path.read_text(encoding="utf-8").strip()


class ConversationReconstructor:
    """Reconstruct full conversations from turn-by-turn CSV data."""

    @staticmethod
    def reconstruct_conversation(df: pd.DataFrame) -> str:
        if "timestamp" in df.columns:
            df = df.sort_values("timestamp")

        conversation_parts = []
        for _, row in df.iterrows():
            if pd.notna(row.get("user_message")) and str(row["user_message"]).strip():
                conversation_parts.append(f"User: {str(row['user_message']).strip()}")

            if pd.notna(row.get("bot_message")) and str(row["bot_message"]).strip():
                conversation_parts.append(f"Bot: {str(row['bot_message']).strip()}")

            if pd.notna(row.get("agent_message")) and str(row["agent_message"]).strip():
                conversation_parts.append(f"Agent: {str(row['agent_message']).strip()}")

        return "\n\n".join(conversation_parts)

    @staticmethod
    def get_conversation_metadata(df: pd.DataFrame) -> Dict:
        return {
            "num_turns": len(df),
            "has_live_chat": bool(df["is_live_chat"].any()) if "is_live_chat" in df.columns else False,
            "has_agent_messages": bool(df["agent_message"].notna().any()) if "agent_message" in df.columns else False,
            "user_feedback": df["user_feedback"].dropna().astype(str).tolist() if "user_feedback" in df.columns else [],
            "intents": df["user_intent"].dropna().astype(str).unique().tolist() if "user_intent" in df.columns else [],
            "start_time": str(df["timestamp"].min()) if "timestamp" in df.columns else None,
            "end_time": str(df["timestamp"].max()) if "timestamp" in df.columns else None,
        }


def verify_models_available(models_to_use: List[str]) -> None:
    """Warn if selected models are not present in local ollama list."""
    try:
        listed = ollama.list()
        if hasattr(listed, "models"):
            model_list = listed.models
        else:
            model_list = listed.get("models", [])

        available_names: List[str] = []
        for model_obj in model_list:
            if hasattr(model_obj, "model"):
                available_names.append(str(model_obj.model))
            elif hasattr(model_obj, "name"):
                available_names.append(str(model_obj.name))
            elif isinstance(model_obj, dict):
                available_names.append(str(model_obj.get("model", model_obj.get("name", ""))))

        for selected in models_to_use:
            if not any(selected in available for available in available_names):
                logger.warning("Model %s not found in local Ollama list", selected)
                logger.warning("Available models: %s", available_names)
                logger.warning("Pull if needed: ollama pull %s", selected)
    except Exception as exc:
        logger.warning("Could not verify models through ollama.list(): %s", exc)


class ConversationClassifier:
    """Classifier using local Ollama models only."""

    def __init__(self, model_name: str, system_prompt: str, temperature: float = 0.1):
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.temperature = temperature

    @staticmethod
    def _confidence_to_bucket(confidence_pct: int) -> str:
        if confidence_pct >= 90:
            return "very sure"
        if confidence_pct >= 75:
            return "sure"
        if confidence_pct >= 60:
            return "slightly sure"
        if confidence_pct >= 45:
            return "slightly unsure"
        if confidence_pct >= 30:
            return "unsure"
        return "very unsure"

    def _fallback_parse(self, text: str) -> Dict:
        confidence_pct = 50
        category = "Undetermined"
        likert = 3

        if re.search(r"\bsuccess(?:ful)?\b", text, re.IGNORECASE):
            category = "Successful"
            likert = 4
        elif re.search(r"\bunsuccess(?:ful)?\b", text, re.IGNORECASE):
            category = "Unsuccessful"
            likert = 2
        elif re.search(r"\bundetermined\b", text, re.IGNORECASE):
            category = "Undetermined"
            likert = 3

        conf_match = re.search(r"(\d+)\s*%", text)
        if conf_match:
            confidence_pct = max(0, min(100, int(conf_match.group(1))))

        return {
            "category": category,
            "confidence_pct": confidence_pct,
            "confidence": self._confidence_to_bucket(confidence_pct),
            "likert_score": likert,
            "reasoning": "Fallback parsing used",
        }

    def _parse_response(self, response_text: str) -> Dict:
        try:
            json_match = re.search(r"\{.*\}", response_text, re.DOTALL)
            if not json_match:
                return self._fallback_parse(response_text)

            raw_json = json_match.group(0)
            result = json.loads(raw_json)

            category_raw = str(result.get("category", "Undetermined")).strip().lower()
            if category_raw in {"successful", "success", "positief", "positive"}:
                category = "Successful"
            elif category_raw in {"unsuccessful", "failure", "negatief", "negative"}:
                category = "Unsuccessful"
            else:
                category = "Undetermined"

            confidence_pct = int(result.get("confidence", 50))
            confidence_pct = max(0, min(100, confidence_pct))

            likert_score = int(result.get("likert_score", 3))
            likert_score = max(1, min(5, likert_score))

            reasoning = str(result.get("reasoning", "Geen toelichting gegeven")).strip()
            if not reasoning:
                reasoning = "Geen toelichting gegeven"

            return {
                "category": category,
                "confidence_pct": confidence_pct,
                "confidence": self._confidence_to_bucket(confidence_pct),
                "likert_score": likert_score,
                "reasoning": reasoning,
            }
        except Exception:
            return self._fallback_parse(response_text)

    def classify_conversation(
        self,
        conversation_id: str,
        conversation_text: str,
        metadata: Dict,
        max_retries: int = 3,
    ) -> Dict:
        user_prompt = (
            "Classificeer het volgende gesprek op basis van de gegeven instructies.\n\n"
            f"GESPREK:\n{conversation_text}\n\n"
            "Geef alleen JSON terug in het gevraagde formaat."
        )

        start_time = time.time()

        for attempt in range(1, max_retries + 1):
            try:
                response = ollama.chat(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    options={
                        "temperature": self.temperature,
                        "num_predict": 450,
                    },
                )

                response_text = response["message"]["content"]
                parsed = self._parse_response(response_text)
                parsed.update(
                    {
                        "conversation_id": conversation_id,
                        "model": self.model_name,
                        "processing_duration_ms": int((time.time() - start_time) * 1000),
                    }
                )
                parsed.update({f"meta_{k}": v for k, v in metadata.items()})
                return parsed
            except Exception as exc:
                logger.warning(
                    "Model %s failed for conversation %s (attempt %d/%d): %s",
                    self.model_name,
                    conversation_id,
                    attempt,
                    max_retries,
                    exc,
                )
                time.sleep(min(2 * attempt, 8))

        return {
            "conversation_id": conversation_id,
            "category": "Error",
            "confidence_pct": 0,
            "confidence": "very unsure",
            "likert_score": 1,
            "reasoning": "Classificatie mislukt na retries",
            "model": self.model_name,
            "processing_duration_ms": int((time.time() - start_time) * 1000),
            **{f"meta_{k}": v for k, v in metadata.items()},
        }


def discover_input_files(data_path: Path) -> List[Path]:
    files: List[Path] = []
    for name in TARGET_INPUT_FILES:
        path = data_path / name
        if path.exists() and path.is_file():
            files.append(path)

    if not files:
        logger.error("No target input files found in %s", data_path)
        logger.error("Expected files: %s", TARGET_INPUT_FILES)

    return files


def reconstruct_dataset(filepath: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
        tuple(original_turn_df, conversation_df)
        conversation_df columns: conversation_id, conversation_text, source_file, metadata_json
    """
    logger.info("Loading %s", filepath)
    turns_df = pd.read_csv(filepath)

    if "conversation_id" not in turns_df.columns:
        raise ValueError(f"Required column conversation_id missing in {filepath.name}")

    grouped = turns_df.groupby("conversation_id", sort=False)
    reconstructor = ConversationReconstructor()

    conversation_rows = []
    for conv_id, conv_df in grouped:
        conversation_rows.append(
            {
                "conversation_id": str(conv_id),
                "conversation_text": reconstructor.reconstruct_conversation(conv_df),
                "source_file": filepath.name,
                "metadata_json": json.dumps(
                    reconstructor.get_conversation_metadata(conv_df),
                    ensure_ascii=False,
                ),
            }
        )

    conv_df = pd.DataFrame(conversation_rows)
    logger.info(
        "Prepared %d reconstructed conversations from %s",
        len(conv_df),
        filepath.name,
    )
    return turns_df, conv_df


def append_rows_csv(rows: List[Dict], csv_path: Path) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    df.to_csv(csv_path, mode="a", header=write_header, index=False)


def load_existing_conversation_ids(csv_path: Path) -> set:
    if not csv_path.exists():
        return set()
    try:
        existing_df = pd.read_csv(csv_path, usecols=["conversation_id"])
        return set(existing_df["conversation_id"].astype(str).tolist())
    except Exception as exc:
        logger.warning("Could not read existing run CSV for resume (%s): %s", csv_path, exc)
        return set()


def write_run_summary_excel(results_df: pd.DataFrame, turns_df: pd.DataFrame, output_xlsx: Path) -> None:
    output_xlsx.parent.mkdir(parents=True, exist_ok=True)

    category_counts = results_df["category"].value_counts() if not results_df.empty else pd.Series(dtype=int)
    confidence_counts = results_df["confidence"].value_counts() if not results_df.empty else pd.Series(dtype=int)
    avg_confidence = float(results_df["confidence_pct"].mean()) if "confidence_pct" in results_df.columns and not results_df.empty else 0.0
    avg_likert = float(results_df["likert_score"].mean()) if "likert_score" in results_df.columns and not results_df.empty else 0.0

    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
        results_df.to_excel(writer, sheet_name="Classifications", index=False)

        summary_df = pd.DataFrame(
            {
                "Metric": [
                    "Total Conversations",
                    "Total Message Turns",
                    "Successful",
                    "Unsuccessful",
                    "Undetermined",
                    "Error",
                    "Avg Confidence (%)",
                    "Avg Likert",
                ],
                "Value": [
                    len(results_df),
                    len(turns_df),
                    int(category_counts.get("Successful", 0)),
                    int(category_counts.get("Unsuccessful", 0)),
                    int(category_counts.get("Undetermined", 0)),
                    int(category_counts.get("Error", 0)),
                    round(avg_confidence, 2),
                    round(avg_likert, 3),
                ],
            }
        )
        summary_df.to_excel(writer, sheet_name="Summary", index=False)

        conf_df = pd.DataFrame(
            {
                "Confidence": confidence_counts.index,
                "Count": confidence_counts.values,
                "Percentage": ((confidence_counts.values / max(len(results_df), 1)) * 100).round(2),
            }
        )
        conf_df.to_excel(writer, sheet_name="Confidence Distribution", index=False)

        if "likert_score" in results_df.columns and not results_df.empty:
            likert_counts = results_df["likert_score"].value_counts().sort_index()
            likert_df = pd.DataFrame(
                {
                    "Likert Score": likert_counts.index,
                    "Count": likert_counts.values,
                    "Percentage": ((likert_counts.values / len(results_df)) * 100).round(2),
                }
            )
            likert_df.to_excel(writer, sheet_name="Likert Distribution", index=False)


def run_single_experiment(
    classifier: ConversationClassifier,
    conv_df: pd.DataFrame,
    turns_df: pd.DataFrame,
    model_name: str,
    iteration: int,
    dataset_name: str,
    run_dir: Path,
    prompt_hash: str,
    checkpoint_every: int,
    resume: bool,
    workers: int = 1,
) -> pd.DataFrame:
    run_dir.mkdir(parents=True, exist_ok=True)

    run_csv = run_dir / "classifications.csv"
    checkpoint_json = run_dir / "checkpoint.json"

    existing_ids = load_existing_conversation_ids(run_csv) if resume else set()
    logger.info(
        "Run start | model=%s iteration=%d dataset=%s | existing rows for resume=%d | workers=%d",
        model_name,
        iteration,
        dataset_name,
        len(existing_ids),
        workers,
    )

    # Filter to only conversations that need processing
    pending_rows = [
        row
        for row in conv_df.itertuples(index=False)
        if str(row.conversation_id) not in existing_ids
    ]
    total_pending = len(pending_rows)

    rows_buffer: List[Dict] = []
    processed_count = 0
    buffer_lock = threading.Lock()

    def _classify_one(row) -> Dict:
        metadata = json.loads(row.metadata_json)
        result = classifier.classify_conversation(
            conversation_id=str(row.conversation_id),
            conversation_text=row.conversation_text,
            metadata=metadata,
        )
        result.update(
            {
                "iteration": iteration,
                "dataset": dataset_name,
                "source_file": row.source_file,
                "prompt_hash": prompt_hash,
                "run_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "conversation_text": row.conversation_text,
            }
        )
        return result

    def _flush_buffer(buf: List[Dict]) -> None:
        """Flush buffer to CSV and update checkpoint (called under lock)."""
        if not buf:
            return
        append_rows_csv(buf, run_csv)
        buf.clear()

        checkpoint_payload = {
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model": model_name,
            "iteration": iteration,
            "dataset": dataset_name,
            "processed_new_rows": processed_count,
            "workers": workers,
            "output_csv": str(run_csv),
        }
        checkpoint_json.write_text(
            json.dumps(checkpoint_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    iterator = tqdm(
        pending_rows,
        total=total_pending,
        desc=f"{dataset_name} | {model_name} | iter {iteration}",
    )

    if workers <= 1:
        # Sequential path — identical behaviour to the original code
        for row in iterator:
            result = _classify_one(row)

            with buffer_lock:
                rows_buffer.append(result)
                processed_count += 1
                if processed_count % checkpoint_every == 0:
                    _flush_buffer(rows_buffer)

            iterator.set_postfix(done=processed_count)

    else:
        # Concurrent path — bounded thread pool for parallel Ollama calls
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_row: Dict[concurrent.futures.Future, object] = {
                executor.submit(_classify_one, row): row
                for row in pending_rows
            }

            for future in concurrent.futures.as_completed(future_to_row):
                result = future.result()

                with buffer_lock:
                    rows_buffer.append(result)
                    processed_count += 1
                    if processed_count % checkpoint_every == 0:
                        _flush_buffer(rows_buffer)

                iterator.set_postfix(done=processed_count)

    # Final flush
    with buffer_lock:
        _flush_buffer(rows_buffer)

    if run_csv.exists():
        results_df = pd.read_csv(run_csv)
    else:
        results_df = pd.DataFrame()

    summary_xlsx = run_dir / "summary.xlsx"
    write_run_summary_excel(results_df, turns_df, summary_xlsx)

    logger.info(
        "Run finished | model=%s iteration=%d dataset=%s | rows=%d",
        model_name,
        iteration,
        dataset_name,
        len(results_df),
    )

    return results_df


def build_model_comparison(all_results: pd.DataFrame, output_file: Path) -> None:
    if all_results.empty:
        return

    by_model_dataset = (
        all_results.groupby(["model", "dataset"], as_index=False)
        .agg(
            total_conversations=("conversation_id", "count"),
            avg_confidence_pct=("confidence_pct", "mean"),
            avg_likert=("likert_score", "mean"),
            error_count=("category", lambda s: int((s == "Error").sum())),
        )
        .round({"avg_confidence_pct": 2, "avg_likert": 3})
    )

    category_counts = pd.crosstab(
        [all_results["model"], all_results["dataset"]],
        all_results["category"],
    ).reset_index()

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        by_model_dataset.to_excel(writer, sheet_name="Model Dataset Summary", index=False)
        category_counts.to_excel(writer, sheet_name="Category Counts", index=False)


def build_stability_report(all_results: pd.DataFrame, output_file: Path) -> None:
    if all_results.empty:
        return

    grouped = all_results.groupby(["model", "dataset", "conversation_id"], as_index=False)

    per_conv = grouped.agg(
        n_rows=("category", "count"),
        category_mode=("category", lambda s: s.mode().iloc[0] if not s.mode().empty else "Undetermined"),
        category_nunique=("category", "nunique"),
        likert_std=("likert_score", "std"),
        confidence_std=("confidence_pct", "std"),
    )

    per_conv["exact_category_agreement"] = (per_conv["category_nunique"] == 1).astype(int)
    per_conv["likert_std"] = per_conv["likert_std"].fillna(0.0)
    per_conv["confidence_std"] = per_conv["confidence_std"].fillna(0.0)

    summary = (
        per_conv.groupby(["model", "dataset"], as_index=False)
        .agg(
            conversations=("conversation_id", "count"),
            exact_agreement_rate=("exact_category_agreement", "mean"),
            mean_likert_std=("likert_std", "mean"),
            mean_confidence_std=("confidence_std", "mean"),
        )
        .round({
            "exact_agreement_rate": 4,
            "mean_likert_std": 4,
            "mean_confidence_std": 4,
        })
    )

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        per_conv.to_excel(writer, sheet_name="Per Conversation", index=False)
        summary.to_excel(writer, sheet_name="Summary", index=False)


def run_experiments(config: ExperimentConfig) -> Optional[pd.DataFrame]:
    config.output_root.mkdir(parents=True, exist_ok=True)

    prompt_loader = PromptLoader(
        system_prompt_path=config.system_prompt_path,
        examples_prompt_path=config.examples_prompt_path,
    )

    verify_models_available(config.models)

    selected_files = discover_input_files(config.data_path)
    if not selected_files:
        return None

    dataset_cache: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]] = {}
    for filepath in selected_files:
        dataset_cache[filepath.stem] = reconstruct_dataset(filepath)

    run_started_at = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = config.output_root / f"experiment_{run_started_at}"
    combined_dir = experiment_dir / "combined"
    combined_dir.mkdir(parents=True, exist_ok=True)

    config_payload = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "models": config.models,
        "iterations": config.iterations,
        "temperature": config.temperature,
        "checkpoint_every": config.checkpoint_every,
        "resume": config.resume,
        "workers": config.workers,
        "data_path": str(config.data_path),
        "target_input_files": TARGET_INPUT_FILES,
        "system_prompt_path": str(config.system_prompt_path),
        "examples_prompt_path": str(config.examples_prompt_path) if config.examples_prompt_path else None,
        "prompt_hash": prompt_loader.prompt_hash,
    }
    (experiment_dir / "experiment_config.json").write_text(
        json.dumps(config_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("=" * 90)
    logger.info("CHATBOT CONVERSATION CLASSIFICATION - EXPERIMENT RUNNER")
    logger.info("=" * 90)
    logger.info("Data path: %s", config.data_path)
    logger.info("Experiment dir: %s", experiment_dir)
    logger.info("Models: %s", config.models)
    logger.info("Iterations per model: %d", config.iterations)
    logger.info("Temperature: %.2f", config.temperature)
    logger.info("Workers: %d", config.workers)
    logger.info("Prompt hash: %s", prompt_loader.prompt_hash)

    all_run_frames: List[pd.DataFrame] = []

    for model_name in config.models:
        classifier = ConversationClassifier(
            model_name=model_name,
            system_prompt=prompt_loader.full_system_prompt,
            temperature=config.temperature,
        )

        for iteration in range(1, config.iterations + 1):
            for dataset_name, (turns_df, conv_df) in dataset_cache.items():
                run_dir = (
                    experiment_dir
                    / f"model={model_name.replace(':', '_')}"
                    / f"iter={iteration}"
                    / f"dataset={dataset_name}"
                )

                run_df = run_single_experiment(
                    classifier=classifier,
                    conv_df=conv_df,
                    turns_df=turns_df,
                    model_name=model_name,
                    iteration=iteration,
                    dataset_name=dataset_name,
                    run_dir=run_dir,
                    prompt_hash=prompt_loader.prompt_hash,
                    checkpoint_every=config.checkpoint_every,
                    resume=config.resume,
                    workers=config.workers,
                )
                all_run_frames.append(run_df)

    if not all_run_frames:
        logger.warning("No results generated.")
        return None

    all_results = pd.concat(all_run_frames, ignore_index=True)
    all_results_csv = combined_dir / "all_runs.csv"
    all_results.to_csv(all_results_csv, index=False)

    comparison_xlsx = combined_dir / "model_comparison.xlsx"
    stability_xlsx = combined_dir / "model_stability.xlsx"

    build_model_comparison(all_results, comparison_xlsx)
    build_stability_report(all_results, stability_xlsx)

    logger.info("=" * 90)
    logger.info("ANALYSIS COMPLETE")
    logger.info("All runs CSV: %s", all_results_csv)
    logger.info("Model comparison: %s", comparison_xlsx)
    logger.info("Model stability: %s", stability_xlsx)
    logger.info("=" * 90)

    return all_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run local Ollama conversation classification experiments"
    )
    parser.add_argument(
        "data_path",
        type=str,
        help="Path to directory containing CSV files",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./output",
        help="Output root directory (default: ./output)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gemma4:e4b", "gpt-oss:20b"],
        help="Ollama models to benchmark",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=3,
        help="Iterations per model (default: 3)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Sampling temperature (default: 0.1)",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=200,
        help="Write checkpoint every N newly processed conversations (default: 200)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume existing run CSVs where possible",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent workers per Ollama call (default: 1). "
             "Use 2 for smaller models like gemma4:e4b on 11 GB VRAM.",
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        default="./prompts/system_prompt_nl.txt",
        help="Path to system prompt text file",
    )
    parser.add_argument(
        "--examples-prompt",
        type=str,
        default="./prompts/examples_nl.txt",
        help="Path to examples prompt text file",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = ExperimentConfig(
        data_path=Path(args.data_path),
        output_root=Path(args.output),
        models=args.models,
        iterations=max(1, int(args.iterations)),
        temperature=float(args.temperature),
        checkpoint_every=max(1, int(args.checkpoint_every)),
        resume=bool(args.resume),
        workers=max(1, int(args.workers)),
        system_prompt_path=Path(args.system_prompt),
        examples_prompt_path=Path(args.examples_prompt) if args.examples_prompt else None,
    )

    run_experiments(config)


if __name__ == "__main__":
    main()
