import torch
import torch.nn as nn

class MultimodalNCF(nn.Module):
    def __init__(self, num_students=1000, num_courses=500, multimodal_dim=1408, emb_dim=128):
        """
        Multimodal Neural Collaborative Filtering (NCF)
        """
        super(MultimodalNCF, self).__init__()
        
        # Collaborative Embeddings
        self.student_emb = nn.Embedding(num_students, emb_dim)
        self.course_emb = nn.Embedding(num_courses, emb_dim)
        
        # Multimodal Projection
        self.multimodal_proj = nn.Sequential(
            nn.Linear(multimodal_dim, emb_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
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
        
        # Initialize embeddings
        nn.init.normal_(self.student_emb.weight, std=0.01)
        nn.init.normal_(self.course_emb.weight, std=0.01)

    def forward(self, student_indices, course_indices, multimodal_features):
        """
        Args:
            student_indices: (batch_size,)
            course_indices: (batch_size,)
            multimodal_features: (batch_size, multimodal_dim)
        Returns:
            logits: (batch_size,)
        """
        # 1. Student Representation
        u_emb = self.student_emb(student_indices)  # (batch_size, emb_dim)
        
        # 2. Course Representation
        c_emb = self.course_emb(course_indices)    # (batch_size, emb_dim)
        m_proj = self.multimodal_proj(multimodal_features) # (batch_size, emb_dim)
        
        # Combine collaborative and multimodal features for the course
        course_rep = c_emb + m_proj
        
        # 3. GMF Component
        gmf_out = u_emb * course_rep # Element-wise multiplication, size: 128
        
        # 4. MLP Component
        mlp_in = torch.cat([u_emb, course_rep], dim=-1) # Concatenation, size: 256
        mlp_out = self.mlp(mlp_in) # Size: 64
        
        # 5. NeuMF (Final Prediction)
        final_in = torch.cat([gmf_out, mlp_out], dim=-1) # Concatenation, size: 192 (128 + 64)
        logits = self.predictor(final_in).squeeze(1)
        
        return logits
