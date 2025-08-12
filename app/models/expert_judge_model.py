# expert_judge_model.py

import torch.nn as nn
# --- MODIFIED: Import AutoTokenizer for a more robust helper ---
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BertTokenizer

class ExpertJudgeCrossEncoder(nn.Module):
    """
    The "Expert Judge" Cross-Encoder model.
    """
    def __init__(self, model_name='bert-base-uncased'):
        """
        Initializes the Cross-Encoder model.
        """
        super().__init__()
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=1
        )

    # --- MODIFIED: The forward method now accepts token_type_ids ---
    def forward(self, input_ids, attention_mask, token_type_ids=None):
        """
        Forward pass for the cross-encoder.
        
        Args:
            input_ids (Tensor): Token IDs for the concatenated sequence.
            attention_mask (Tensor): Attention mask for the input sequence.
            token_type_ids (Tensor, optional): Segment IDs to distinguish query from chunk. Defaults to None.
        """
        # Pass all arguments to the underlying Hugging Face model.
        # It will use token_type_ids if the model architecture supports it (like BERT).
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        return outputs.logits

# --- MODIFIED: A more robust tokenizer helper function ---
def get_tokenizer(model_name='bert-base-uncased'):
    """
    Helper function to get the tokenizer corresponding to the model.
    Using AutoTokenizer is generally safer.
    """
    return AutoTokenizer.from_pretrained(model_name)