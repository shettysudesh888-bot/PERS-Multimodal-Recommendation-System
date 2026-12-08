import torch
import torch.nn as nn

class MultimodalNCF_Balanced(nn.Module):
    """
    Multimodal NCF with learnable modality scaling parameter alpha and LayerNorm.
    course_rep = c_emb + alpha * LayerNorm(m_proj)
    Prevents the 1408-dim multimodal projection from drowning out the collaborative embedding.
    """
    def __init__(self, num_students=1000, num_courses=500, multimodal_dim=1408, emb_dim=128, init_alpha=0.2):
        super(MultimodalNCF_Balanced, self).__init__()
        
        self.student_emb = nn.Embedding(num_students, emb_dim)
        self.course_emb = nn.Embedding(num_courses, emb_dim)
        
        self.multimodal_proj = nn.Sequential(
            nn.Linear(multimodal_dim, emb_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.LayerNorm(emb_dim)
        )
        
        # Learnable scaling parameter for multimodal contribution
        self.alpha = nn.Parameter(torch.tensor(init_alpha, dtype=torch.float32))
        self.emb_ln = nn.LayerNorm(emb_dim)
        
        # MLP Component
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Prediction Component (GMF + MLP)
        self.predictor = nn.Sequential(
            nn.Linear(emb_dim + 64, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1)
        )
        
        nn.init.normal_(self.student_emb.weight, std=0.05)
        nn.init.normal_(self.course_emb.weight, std=0.05)

    def forward(self, student_indices, course_indices, multimodal_features):
        u_emb = self.student_emb(student_indices)
        c_emb = self.course_emb(course_indices)
        m_proj = self.multimodal_proj(multimodal_features)
        
        # Balanced course representation
        course_rep = self.emb_ln(c_emb) + self.alpha * m_proj
        
        gmf_out = u_emb * course_rep
        mlp_in = torch.cat([u_emb, course_rep], dim=-1)
        mlp_out = self.mlp(mlp_in)
        
        final_in = torch.cat([gmf_out, mlp_out], dim=-1)
        logits = self.predictor(final_in).squeeze(-1)
        return logits
