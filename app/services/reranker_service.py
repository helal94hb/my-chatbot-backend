import logging
import torch
from typing import List, Dict
from transformers import PreTrainedTokenizer
import math
import os
# --- MODIFIED: Import your custom model architecture ---
from app.models.expert_judge_model import ExpertJudgeCrossEncoder, get_tokenizer

from app.core import state
from app.core.config import settings

logger = logging.getLogger(__name__)

def load_reranker_model():
    """
    Loads the custom-trained ExpertJudgeCrossEncoder model and its tokenizer
    into the state object.
    """
    if state.reranker_model_loaded:
        logger.info("Re-ranker model already loaded in state.")
        return True

    model_path = settings.RERANKER_MODEL_PATH
    base_model_name = settings.RERANKER_MODEL_NAME
    logger.info(f"Loading custom ExpertJudgeCrossEncoder from: {model_path}")
    logger.info(f"Using base model architecture: {base_model_name}")

    try:
        # 1. Instantiate the model structure
        model = ExpertJudgeCrossEncoder(model_name=base_model_name)
        
        # 2. Load the saved weights (the state_dict) into the model structure
        model.load_state_dict(torch.load(model_path, map_location=state.device))
        
        # 3. Set up the model for inference
        model.to(state.device)
        model.eval()
        
        # 4. Load the corresponding tokenizer
        tokenizer = get_tokenizer(model_name=base_model_name)

        # 5. Store both in the state
        state.reranker_model = model
        state.reranker_tokenizer = tokenizer
        state.reranker_model_loaded = True
        
        logger.info("Custom ExpertJudgeCrossEncoder model and tokenizer loaded successfully.")
        return True
    except Exception as e:
        logger.exception(f"Failed to load custom Cross-Encoder model: {e}")
        return False

### MODIFIED: The function now accepts 'metadata_map' to construct the enriched input ###
def rerank_chunks(query: str, chunks: List[Dict], metadata_map: Dict) -> List[Dict]:
    """
    Re-ranks chunks using the custom ExpertJudgeCrossEncoder with enriched metadata.

    Args:
        query (str): The user's original query.
        chunks (List[Dict]]): List of candidate chunk dictionaries (e.g., [{'id': '..', 'text': '...'}]).
        metadata_map (Dict): The full dictionary mapping chunk IDs to their metadata.

    Returns:
        List[Dict]]: The chunks sorted by the new relevance scores.
    """
    if not state.reranker_model_loaded or not chunks:
        logger.warning("Re-ranker not loaded or no chunks provided. Returning original order.")
        return chunks

    logger.info(f"Re-ranking {len(chunks)} chunks with custom Expert Judge...")

    model = state.reranker_model
    tokenizer: PreTrainedTokenizer = state.reranker_tokenizer
    scores = []

    with torch.no_grad():
        enriched_inputs = []
        # Iterate through the candidate chunks passed from the API
        for chunk in chunks:
            chunk_id = chunk.get("id")
            # Look up the full metadata for this chunk
            metadata = metadata_map.get(chunk_id, {})
            
            # This format must exactly match the one used during training
            enriched_input = (
                f"{query} [SEP] Module: {metadata.get('module_cluster', 'N/A')} "
                f"[SEP] Type: {metadata.get('page_type', 'N/A')} "
                f"[SEP] File: {os.path.basename(metadata.get('original_file', 'N/A'))} "
                f"[SEP] Chunk: {chunk.get('text', '')}" # Get text from the passed chunk dict
            )
            enriched_inputs.append(enriched_input)

        # Tokenize the entire list of enriched strings
        encoded = tokenizer(
            enriched_inputs,
            padding=True,
            truncation=True,
            return_tensors='pt',
            max_length=512
        )
        
        encoded = {k: v.to(state.device) for k, v in encoded.items()}
        
        logits = model(input_ids=encoded['input_ids'], attention_mask=encoded['attention_mask'])
        scores = torch.sigmoid(logits).squeeze().cpu().numpy()

    # Add the new, more accurate score to each chunk dictionary
    if len(chunks) == 1:
        chunks[0]['rerank_score'] = float(scores)
    else:
        for i, chunk in enumerate(chunks):
            # The 'score' key is updated to 'rerank_score' for clarity
            chunk['rerank_score'] = scores[i]

    # Sort the chunks by the new score in descending order
    sorted_chunks = sorted(chunks, key=lambda x: x.get('rerank_score', 0.0), reverse=True)

    logger.debug("--- Top 5 Custom Re-ranked Chunks ---")
    for i, chunk in enumerate(sorted_chunks[:5]):
        logger.debug(f"   {i+1}. Chunk ID: {chunk.get('id', 'N/A')} | New Score: {chunk.get('rerank_score', 0.0):.4f}")
    logger.debug("--------------------------------")

    return sorted_chunks