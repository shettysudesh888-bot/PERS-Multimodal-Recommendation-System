import torch
import torch.nn as nn
import torch.nn.functional as F

class MultimodalTransformer(nn.Module):
    def __init__(self, num_students=1000, 
                 text_dim=384, audio_dim=512, video_dim=512, 
                 d_model=128, nhead=4, num_layers=2, dropout=0.1):
        """
        Multimodal Transformer for predicting student-course interactions.
        Fuses student, text, audio, and video representations using self-attention.
        """
        super(MultimodalTransformer, self).__init__()
        
        # 1. Student Embedding
        self.student_emb = nn.Embedding(num_students, d_model)
        
        # 2. Modality Projections
        self.text_proj = nn.Linear(text_dim, d_model)
        self.audio_proj = nn.Linear(audio_dim, d_model)
        self.video_proj = nn.Linear(video_dim, d_model)
        
        # 3. Modality Type Embeddings (to distinguish student, text, audio, video tokens)
        self.modality_emb = nn.Embedding(4, d_model)
        
        # 4. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 5. Prediction Head
        self.predictor = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1)
        )
        
        # Initialize embeddings
        nn.init.normal_(self.student_emb.weight, std=0.02)
        nn.init.normal_(self.modality_emb.weight, std=0.02)

    def forward(self, student_indices, text_feats, audio_feats, video_feats):
        """
        Args:
            student_indices: (batch_size,)
            text_feats: (batch_size, text_dim)
            audio_feats: (batch_size, audio_dim)
            video_feats: (batch_size, video_dim)
        Returns:
            logits: (batch_size,)
        """
        batch_size = student_indices.size(0)
        
        # Embed and project all modalities -> (batch_size, d_model)
        h_student = self.student_emb(student_indices)
        h_text = self.text_proj(text_feats)
        h_audio = self.audio_proj(audio_feats)
        h_video = self.video_proj(video_feats)
        
        # Stack into sequence -> (batch_size, seq_len=4, d_model)
        # Order: [STUDENT, TEXT, AUDIO, VIDEO]
        seq = torch.stack([h_student, h_text, h_audio, h_video], dim=1)
        
        # Add Modality Embeddings
        # modality_ids: [0, 1, 2, 3] repeated for batch
        modality_ids = torch.arange(4, device=seq.device).unsqueeze(0).expand(batch_size, -1)
        mod_embeddings = self.modality_emb(modality_ids) # (batch_size, 4, d_model)
        
        seq = seq + mod_embeddings
        
        # Pass through Transformer -> (batch_size, seq_len=4, d_model)
        out_seq = self.transformer(seq)
        
        # Extract the enhanced student token (the 0-th token)
        # Alternatively, we could average pool out_seq.mean(dim=1)
        # Using the student token acts like a [CLS] token for the student's perspective on the course.
        student_cls = out_seq[:, 0, :]
        
        # Predict interaction
        logits = self.predictor(student_cls).squeeze(1)
        
        return logits
