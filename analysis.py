"""
Chatbot Conversation Classification Script - Multi-turn Conversations
Handles CSV files where each row is a single message turn
"""

import os
import json
import pandas as pd
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import ollama
from datetime import datetime
import logging
from tqdm import tqdm

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('conversation_analysis.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ConversationReconstructor:
    """Reconstruct full conversations from turn-by-turn CSV data."""
    
    @staticmethod
    def reconstruct_conversation(df: pd.DataFrame) -> str:
        """
        Reconstruct a conversation from a DataFrame of turns.
        
        Args:
            df: DataFrame containing turns of a single conversation
            
        Returns:
            Formatted conversation string
        """
        # Sort by timestamp to ensure correct order
        df = df.sort_values('timestamp')
        
        conversation_parts = []
        
        for idx, row in df.iterrows():
            # Add user message if present
            if pd.notna(row.get('user_message')) and str(row['user_message']).strip():
                user_msg = str(row['user_message']).strip()
                conversation_parts.append(f"User: {user_msg}")
            
            # Add bot message if present
            if pd.notna(row.get('bot_message')) and str(row['bot_message']).strip():
                bot_msg = str(row['bot_message']).strip()
                conversation_parts.append(f"Bot: {bot_msg}")
            
            # Add agent message if present (indicates handover)
            if pd.notna(row.get('agent_message')) and str(row['agent_message']).strip():
                agent_msg = str(row['agent_message']).strip()
                conversation_parts.append(f"Agent: {agent_msg}")
        
        return "\n\n".join(conversation_parts)
    
    @staticmethod
    def get_conversation_metadata(df: pd.DataFrame) -> Dict:
        """Extract metadata about the conversation."""
        return {
            'num_turns': len(df),
            'has_live_chat': df['is_live_chat'].any() if 'is_live_chat' in df.columns else False,
            'has_agent_messages': df['agent_message'].notna().any() if 'agent_message' in df.columns else False,
            'user_feedback': df['user_feedback'].dropna().tolist() if 'user_feedback' in df.columns else [],
            'intents': df['user_intent'].dropna().unique().tolist() if 'user_intent' in df.columns else [],
            'start_time': df['timestamp'].min() if 'timestamp' in df.columns else None,
            'end_time': df['timestamp'].max() if 'timestamp' in df.columns else None,
        }


class ConversationClassifier:
    """Classifier for chatbot conversations using local LLM."""
    
    def __init__(self, model_name: str = "gemma2:27b", temperature: float = 0.1):
        """Initialize the classifier."""
        self.model_name = model_name
        self.temperature = temperature
        self.system_prompt = self._build_system_prompt()
        
        # Verify model is available
        try:
            models = ollama.list()
            # Handle both dict-like and object-like response from ollama.list()
            if hasattr(models, 'models'):
                model_list = models.models
            else:
                model_list = models.get('models', [])
            
            model_names = []
            for m in model_list:
                # Try different ways to access model name
                if hasattr(m, 'model'):
                    model_names.append(m.model)
                elif hasattr(m, 'name'):
                    model_names.append(m.name)
                elif isinstance(m, dict):
                    model_names.append(m.get('model', m.get('name', '')))
            
            if model_names and not any(model_name in m for m in model_names):
                logger.warning(f"Model {model_name} not found. Available models: {model_names}")
                logger.info(f"Run: ollama pull {model_name}")
        except Exception as e:
            logger.warning(f"Could not verify Ollama models: {e}")
            logger.info("Continuing anyway - will fail later if model is not available")
    
    def _build_system_prompt(self) -> str:
        """Build the system prompt based on the research document."""
        return """Je bent een AI-taalmodel van de overheid. In jouw rol kijk je naar gesprekken tussen chatbots en gebruikers, waarbij je ervaringen uit het echte leven weerspiegelt met betrekking tot het opvragen van informatie over het registreren van dieren of het wijzigingen van gegevens doorgeven aan de overheid.

Classificeer elk gesprek in een van de categorieën (positief, negatief of neutraal) op basis van de onderstaande indicatoren.

**POSITIVE INDICATORS:**
- Geen overdracht gevraagd naar live agent
- Geen herhaalde bot berichten
- Gebruiker zegt bedankt (bijv. "bedankt", "dank je")
- Positieve afsluiting (bijv. "Prettige dag toegewenst")
- Emoji's zoals :-)
- Gebruiker spreekt de chatbot bij naam aan
- Geen negatieve indicatoren aanwezig

**NEGATIVE INDICATORS:**
- Gebruiker vraagt om overdracht naar mens/agent
- Gebruiker geeft aan niet geholpen te zijn / niet te vinden wat ze zochten
- Herhaalde bot berichten (dezelfde boodschap meerdere keren)
- Bot geeft antwoord buiten scope
- Gebruiker gebruikt negatieve woorden of vloekt
- Overdracht naar live chat agent (Agent: berichten in gesprek)
- Geen positieve indicatoren aanwezig

**NEUTRAL:**
- Gesprekken die niet duidelijk positief of negatief zijn

Voor elke classificatie, geef:
1. Category: Positive, Negative, of Neutral
2. Confidence: Percentage (0-100%) van je zekerheid
3. Likert Score: 1 (zeer negatief), 2 (negatief), 3 (neutraal), 4 (positief), 5 (zeer positief)
4. Reasoning: Korte uitleg van je classificatie (max 2 zinnen)

Antwoord ALTIJD in dit exacte JSON formaat zonder extra tekst:
{
  "category": "Positive|Negative|Neutral",
  "confidence": 85,
  "likert_score": 4,
  "reasoning": "Korte uitleg hier"
}"""

    def classify_conversation(self, conversation: str, conversation_id: str = None, metadata: Dict = None) -> Dict:
        """Classify a single conversation."""
        try:
            # Prepare the prompt
            user_prompt = f"""Classificeer het volgende gesprek:

GESPREK:
{conversation}

Geef je antwoord in JSON formaat zoals gespecificeerd."""

            # Call the LLM
            response = ollama.chat(
                model=self.model_name,
                messages=[
                    {'role': 'system', 'content': self.system_prompt},
                    {'role': 'user', 'content': user_prompt}
                ],
                options={
                    'temperature': self.temperature,
                    'num_predict': 500
                }
            )
            
            # Extract and parse the response
            response_text = response['message']['content']
            result = self._parse_response(response_text)
            
            # Add metadata
            result['conversation_id'] = conversation_id
            result['model'] = self.model_name
            
            # Add conversation metadata if provided
            if metadata:
                result.update({f'meta_{k}': v for k, v in metadata.items()})
            
            return result
            
        except Exception as e:
            logger.error(f"Error classifying conversation {conversation_id}: {e}")
            return {
                'conversation_id': conversation_id,
                'category': 'Error',
                'confidence': 0,
                'likert_score': 0,
                'reasoning': f"Error: {str(e)}",
                'model': self.model_name,
            }
    
    def _confidence_to_category(self, confidence_pct: int) -> str:
        """Convert confidence percentage to categorical label."""
        if confidence_pct >= 90:
            return "very sure"
        elif confidence_pct >= 75:
            return "sure"
        elif confidence_pct >= 60:
            return "slightly sure"
        elif confidence_pct >= 45:
            return "slightly unsure"
        elif confidence_pct >= 30:
            return "unsure"
        else:
            return "very unsure"
    
    def _parse_response(self, response_text: str) -> Dict:
        """Parse the LLM response to extract structured data."""
        try:
            # Try to find JSON in the response
            json_match = re.search(r'\{[^}]+\}', response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                result = json.loads(json_str)
                
                # Validate and normalize
                result['category'] = result.get('category', 'Neutral')
                confidence_pct = int(result.get('confidence', 50))
                result['confidence_pct'] = confidence_pct
                result['confidence'] = self._confidence_to_category(confidence_pct)
                result['likert_score'] = int(result.get('likert_score', 3))
                result['reasoning'] = result.get('reasoning', 'No reasoning provided')
                
                return result
            else:
                logger.warning("No JSON found in response, attempting fallback parsing")
                return self._fallback_parse(response_text)
                
        except json.JSONDecodeError as e:
            logger.warning(f"JSON parsing failed: {e}, attempting fallback")
            return self._fallback_parse(response_text)
    
    def _fallback_parse(self, text: str) -> Dict:
        """Fallback parsing if JSON extraction fails."""
        confidence_pct = 50
        
        result = {
            'category': 'Neutral',
            'confidence_pct': confidence_pct,
            'confidence': self._confidence_to_category(confidence_pct),
            'likert_score': 3,
            'reasoning': 'Fallback parsing used'
        }
        
        # Try to extract category
        if re.search(r'\bpositive?\b', text, re.IGNORECASE):
            result['category'] = 'Positive'
            result['likert_score'] = 4
        elif re.search(r'\bnegative?\b', text, re.IGNORECASE):
            result['category'] = 'Negative'
            result['likert_score'] = 2
        
        # Try to extract confidence
        conf_match = re.search(r'(\d+)\s*%', text)
        if conf_match:
            confidence_pct = int(conf_match.group(1))
            result['confidence_pct'] = confidence_pct
            result['confidence'] = self._confidence_to_category(confidence_pct)
        
        return result


def process_csv_file(
    filepath: Path,
    classifier: ConversationClassifier,
    output_dir: Path
) -> pd.DataFrame:
    """
    Process a single CSV file containing turn-by-turn conversations.
    
    Args:
        filepath: Path to CSV file
        classifier: ConversationClassifier instance
        output_dir: Directory to save outputs
        
    Returns:
        DataFrame with classification results
    """
    logger.info(f"\n{'='*80}")
    logger.info(f"Processing: {filepath.name}")
    logger.info(f"{'='*80}")
    
    # Load CSV
    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df)} message turns from {filepath.name}")
    
    # Check for required columns
    required_cols = ['conversation_id']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        logger.error(f"Missing required columns: {missing_cols}")
        return pd.DataFrame()
    
    # Group by conversation_id
    grouped = df.groupby('conversation_id')
    num_conversations = len(grouped)
    logger.info(f"Found {num_conversations} unique conversations")
    
    # Process each conversation
    results = []
    reconstructor = ConversationReconstructor()
    
    for idx, (conv_id, conv_df) in enumerate(tqdm(grouped, desc=f"Classifying {filepath.stem}"), 1):
        # Reconstruct conversation
        conversation_text = reconstructor.reconstruct_conversation(conv_df)
        
        # Get metadata
        metadata = reconstructor.get_conversation_metadata(conv_df)
        
        # Classify
        result = classifier.classify_conversation(
            conversation_text,
            conversation_id=str(conv_id),
            metadata=metadata
        )
        
        # Add full conversation text
        result['conversation_text'] = conversation_text
        result['source_file'] = filepath.name
        
        results.append(result)
        
        # Show sample results every 10 conversations
        if idx % 10 == 0:
            logger.info(f"\n{'─'*80}")
            logger.info(f"📊 SAMPLE RESULTS (after {idx}/{num_conversations} conversations)")
            logger.info(f"{'─'*80}")
            
            # Show last 3 results
            recent_results = results[-3:]
            for i, res in enumerate(recent_results, 1):
                logger.info(f"\n[Sample {i}]")
                logger.info(f"  Conversation ID: {res['conversation_id']}")
                logger.info(f"  Category: {res['category']}")
                logger.info(f"  Likert Score: {res['likert_score']}/5")
                logger.info(f"  Confidence: {res['confidence']}")
                logger.info(f"  Reasoning: {res['reasoning']}")
                
                # Show snippet of conversation (first 150 chars)
                conv_snippet = res['conversation_text'][:150].replace('\n', ' ')
                logger.info(f"  Conversation: {conv_snippet}...")
            
            logger.info(f"{'─'*80}\n")
        
        # Save checkpoint every 1000 conversations
        if idx % 1000 == 0:
            checkpoint_file = output_dir / filepath.stem / f"checkpoint_{idx}.xlsx"
            checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
            
            logger.info(f"\n💾 CHECKPOINT: Saving intermediate results to {checkpoint_file.name}")
            
            checkpoint_df = pd.DataFrame(results)
            with pd.ExcelWriter(checkpoint_file, engine='openpyxl') as writer:
                checkpoint_df.to_excel(writer, sheet_name='Checkpoint', index=False)
            
            logger.info(f"✓ Checkpoint saved ({len(results)} conversations so far)\n")
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Generate summary statistics
    logger.info(f"\n{'='*80}")
    logger.info(f"SUMMARY: {filepath.name}")
    logger.info(f"{'='*80}")
    
    category_counts = results_df['category'].value_counts()
    logger.info(f"\nCategory Distribution:")
    for category, count in category_counts.items():
        percentage = (count / len(results_df)) * 100
        logger.info(f"  {category}: {count} ({percentage:.1f}%)")
    
    confidence_counts = results_df['confidence'].value_counts()
    logger.info(f"\nConfidence Distribution:")
    for conf, count in confidence_counts.items():
        percentage = (count / len(results_df)) * 100
        logger.info(f"  {conf}: {count} ({percentage:.1f}%)")
    
    avg_confidence_pct = results_df['confidence_pct'].mean() if 'confidence_pct' in results_df.columns else 0
    logger.info(f"\nAverage Confidence: {avg_confidence_pct:.1f}%")
    
    avg_likert = results_df['likert_score'].mean()
    logger.info(f"Average Likert Score: {avg_likert:.2f}")
    
    # Check for live chat handovers
    if 'meta_has_live_chat' in results_df.columns:
        handover_count = results_df['meta_has_live_chat'].sum()
        logger.info(f"Conversations with live chat handover: {handover_count}")
    
    # Save results for this file
    file_output_dir = output_dir / filepath.stem
    file_output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = file_output_dir / f"{filepath.stem}_classified.xlsx"
    logger.info(f"\nSaving results to {output_file}...")
    
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        # Main results
        results_df.to_excel(writer, sheet_name='Classifications', index=False)
        
        # Summary statistics
        summary_data = {
            'Metric': [
                'Source File',
                'Total Conversations',
                'Total Message Turns',
                'Positive',
                'Negative',
                'Neutral',
                'Avg Confidence (%)',
                'Avg Likert Score',
                'Live Chat Handovers'
            ],
            'Value': [
                filepath.name,
                len(results_df),
                len(df),
                category_counts.get('Positive', 0),
                category_counts.get('Negative', 0),
                category_counts.get('Neutral', 0),
                f"{avg_confidence_pct:.1f}%",
                f"{avg_likert:.2f}",
                handover_count if 'meta_has_live_chat' in results_df.columns else 'N/A'
            ]
        }
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, sheet_name='Summary', index=False)
        
        # Confidence distribution
        confidence_dist = results_df['confidence'].value_counts()
        confidence_df = pd.DataFrame({
            'Confidence': confidence_dist.index,
            'Count': confidence_dist.values,
            'Percentage': (confidence_dist.values / len(results_df) * 100).round(1)
        })
        confidence_df.to_excel(writer, sheet_name='Confidence Distribution', index=False)
        
        # Detailed breakdown
        if len(results_df) > 0:
            # Likert distribution
            likert_dist = results_df['likert_score'].value_counts().sort_index()
            likert_df = pd.DataFrame({
                'Likert Score': likert_dist.index,
                'Count': likert_dist.values,
                'Percentage': (likert_dist.values / len(results_df) * 100).round(1)
            })
            likert_df.to_excel(writer, sheet_name='Likert Distribution', index=False)
    
    logger.info(f"Results saved to {file_output_dir}/")
    
    return results_df


def main(data_path: str, output_dir: str = None, model_name: str = "gemma2:27b"):
    """
    Main analysis pipeline.
    
    Args:
        data_path: Path to directory containing CSV files
        output_dir: Path to save results (default: ./output)
        model_name: Ollama model to use
    """
    # Setup paths
    data_path = Path(data_path)
    if output_dir is None:
        output_dir = Path.cwd() / "output"
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("="*80)
    logger.info("CHATBOT CONVERSATION CLASSIFICATION ANALYSIS")
    logger.info("="*80)
    logger.info(f"Data path: {data_path}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Model: {model_name}")
    
    # Find all CSV files
    csv_files = list(data_path.glob("*.csv"))
    
    if not csv_files:
        logger.error(f"No CSV files found in {data_path}")
        return
    
    logger.info(f"\nFound {len(csv_files)} CSV file(s) to process:")
    for f in csv_files:
        logger.info(f"  - {f.name}")
    
    # Initialize classifier
    logger.info(f"\nInitializing classifier with model: {model_name}")
    classifier = ConversationClassifier(model_name=model_name)
    
    # Process each CSV file
    all_results = []
    
    for csv_file in csv_files:
        results_df = process_csv_file(csv_file, classifier, output_dir)
        if not results_df.empty:
            all_results.append(results_df)
    
    # Create combined summary
    if all_results:
        logger.info(f"\n{'='*80}")
        logger.info("COMBINED SUMMARY (ALL FILES)")
        logger.info(f"{'='*80}")
        
        combined_df = pd.concat(all_results, ignore_index=True)
        
        # Overall statistics
        total_convs = len(combined_df)
        category_counts = combined_df['category'].value_counts()
        avg_confidence_pct = combined_df['confidence_pct'].mean() if 'confidence_pct' in combined_df.columns else 0
        avg_likert = combined_df['likert_score'].mean()
        
        logger.info(f"\nTotal Conversations: {total_convs}")
        logger.info(f"\nOverall Category Distribution:")
        for category, count in category_counts.items():
            percentage = (count / total_convs) * 100
            logger.info(f"  {category}: {count} ({percentage:.1f}%)")
        
        confidence_counts = combined_df['confidence'].value_counts()
        logger.info(f"\nOverall Confidence Distribution:")
        for conf, count in confidence_counts.items():
            percentage = (count / total_convs) * 100
            logger.info(f"  {conf}: {count} ({percentage:.1f}%)")
        
        logger.info(f"\nOverall Average Confidence: {avg_confidence_pct:.1f}%")
        logger.info(f"Overall Average Likert Score: {avg_likert:.2f}")
        
        # Save combined results
        combined_output = output_dir / "combined_results.xlsx"
        logger.info(f"\nSaving combined results to {combined_output}...")
        
        with pd.ExcelWriter(combined_output, engine='openpyxl') as writer:
            # All classifications
            combined_df.to_excel(writer, sheet_name='All Classifications', index=False)
            
            # Combined summary
            summary_data = {
                'Metric': [
                    'Total Conversations',
                    'Total CSV Files',
                    'Positive',
                    'Negative', 
                    'Neutral',
                    'Avg Confidence (%)',
                    'Avg Likert Score',
                    'Model Used',
                    'Analysis Date'
                ],
                'Value': [
                    total_convs,
                    len(csv_files),
                    category_counts.get('Positive', 0),
                    category_counts.get('Negative', 0),
                    category_counts.get('Neutral', 0),
                    f"{avg_confidence_pct:.1f}%",
                    f"{avg_likert:.2f}",
                    model_name,
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                ]
            }
            summary_df = pd.DataFrame(summary_data)
            summary_df.to_excel(writer, sheet_name='Combined Summary', index=False)
            
            # Overall confidence distribution
            confidence_dist = combined_df['confidence'].value_counts()
            confidence_df = pd.DataFrame({
                'Confidence': confidence_dist.index,
                'Count': confidence_dist.values,
                'Percentage': (confidence_dist.values / total_convs * 100).round(1)
            })
            confidence_df.to_excel(writer, sheet_name='Confidence Distribution', index=False)
            
            # By source file
            by_file = combined_df.groupby('source_file').agg({
                'conversation_id': 'count',
                'confidence_pct': 'mean',
                'likert_score': 'mean'
            }).round(2)
            by_file.columns = ['Num Conversations', 'Avg Confidence (%)', 'Avg Likert']
            
            # Add category counts
            category_pivot = pd.crosstab(
                combined_df['source_file'],
                combined_df['category']
            )
            by_file = by_file.join(category_pivot)
            by_file.to_excel(writer, sheet_name='By Source File')
    
    logger.info("\n" + "="*80)
    logger.info("ANALYSIS COMPLETE!")
    logger.info("="*80)
    logger.info(f"Results saved to: {output_dir}/")
    
    return combined_df if all_results else None


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Classify chatbot conversations from turn-by-turn CSV data'
    )
    parser.add_argument(
        'data_path',
        type=str,
        help='Path to directory containing CSV files'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output directory path (default: ./output)'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='gemma2:27b',
        help='Ollama model to use (default: gemma2:27b)'
    )
    
    args = parser.parse_args()
    
    # Run analysis
    results = main(
        data_path=args.data_path,
        output_dir=args.output,
        model_name=args.model
    )