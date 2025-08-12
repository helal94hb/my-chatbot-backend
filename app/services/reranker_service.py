import logging
import torch
from typing import List, Dict
from transformers import PreTrainedTokenizer
import math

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

def rerank_chunks(query: str, chunks: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """
    Re-ranks chunks using the custom ExpertJudgeCrossEncoder.

    Args:
        query (str): The user's original query.
        chunks (List[Dict[str, str]]): List of chunk dictionaries, each with 'id' and 'text'.

    Returns:
        List[Dict[str, str]]: The chunks sorted by the new relevance scores.
    """
    if not state.reranker_model_loaded or not chunks:
        logger.warning("Re-ranker not loaded or no chunks provided. Returning original order.")
        return chunks

    logger.info(f"Re-ranking {len(chunks)} chunks with custom Expert Judge...")

    model: ExpertJudgeCrossEncoder = state.reranker_model
    tokenizer: PreTrainedTokenizer = state.reranker_tokenizer
    scores = []

    
    with torch.no_grad():
            # Create pairs for ALL chunks at once
            model_input = [query] * len(chunks)
            model_input_texts = [chunk['text'] for chunk in chunks]

            # Tokenize the entire set of 100 pairs
            encoded = tokenizer(
                model_input, model_input_texts,
                padding=True, truncation=True, return_tensors='pt', max_length=512
            )
            
            # Move the full batch to the GPU
            encoded = {k: v.to(state.device) for k, v in encoded.items()}
            
            # Get all logits from the model in one single forward pass
            logits = model(**encoded)
            scores = torch.sigmoid(logits).squeeze().cpu().numpy()

    # Add the new, more accurate score to each chunk dictionary
    for i, chunk in enumerate(chunks):
        chunk['rerank_score'] = scores[i]

    # Sort the chunks by the new score in descending order
    sorted_chunks = sorted(chunks, key=lambda x: x['rerank_score'], reverse=True)

    logger.debug("--- Top 5 Custom Re-ranked Chunks ---")
    for i, chunk in enumerate(sorted_chunks[:5]):
        logger.debug(f"  {i+1}. Chunk ID: {chunk['id']} | New Score: {chunk['rerank_score']:.4f}")
    logger.debug("--------------------------------")

    return sorted_chunks