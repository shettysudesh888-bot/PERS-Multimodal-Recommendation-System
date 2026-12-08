import torch
import torch.nn as nn
import torch.nn.functional as F

class MMGCN(nn.Module):
    def __init__(self, num_students=1000, num_courses=500, multimodal_dim=1408, emb_dim=128):
        """
        Multimodal Graph Convolutional Network (MMGCN)
        """
        super(MMGCN, self).__init__()
        
        # Student embeddings (trainable)
        self.student_emb = nn.Embedding(num_students, emb_dim)
        
        # Course embeddings reduction from multimodal features
        self.course_proj = nn.Sequential(
            nn.Linear(multimodal_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, emb_dim)
        )
        
        # Graph convolution layers
        self.gcn1 = nn.Linear(emb_dim, emb_dim)
        self.gcn2 = nn.Linear(emb_dim, emb_dim)
        
        # Prediction network (takes concatenated student and course embeddings)
        self.predictor = nn.Sequential(
            nn.Linear(emb_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )
        
        # Initialize embeddings
        nn.init.normal_(self.student_emb.weight, std=0.1)

    def forward(self, norm_adj, multimodal_features, student_indices, course_indices):
        """
        Forward pass using the entire graph structure.
        
        Args:
            norm_adj: Sparse tensor of shape (N, N) where N = num_students + num_courses, normalized
            multimodal_features: Tensor of shape (num_courses, multimodal_dim)
            student_indices: batch of student indices
            course_indices: batch of course indices
        Returns:
            logits: Predicted scores for the batch
        """
        # 1. Initial embeddings
        u_emb_0 = self.student_emb.weight # (num_students, emb_dim)
        i_emb_0 = self.course_proj(multimodal_features) # (num_courses, emb_dim)
        
        # Combine to form node features
        e_0 = torch.cat([u_emb_0, i_emb_0], dim=0) # (N, emb_dim)
        
        # 2. Graph Propagation Layer 1
        # Sparse matrix multiplication for message passing
        e_1 = torch.sparse.mm(norm_adj, e_0)
        e_1 = F.leaky_relu(self.gcn1(e_1))
        
        # 3. Graph Propagation Layer 2
        e_2 = torch.sparse.mm(norm_adj, e_1)
        e_2 = F.leaky_relu(self.gcn2(e_2))
        
        # The final embeddings for this forward pass are the output of the last GCN layer
        # (Could also sum e_0 + e_1 + e_2, but this satisfies standard GCN)
        e_final = e_2
        
        # Split back into students and courses
        num_students = self.student_emb.weight.shape[0]
        final_u_emb = e_final[:num_students]
        final_i_emb = e_final[num_students:]
        
        # 4. Gather embeddings for the specific batch
        batch_u = final_u_emb[student_indices]
        batch_i = final_i_emb[course_indices]
        
        # 5. Prediction via MLP
        concat_emb = torch.cat([batch_u, batch_i], dim=1)
        logits = self.predictor(concat_emb).squeeze(1)
        
        return logits

    def get_embeddings(self, norm_adj, multimodal_features):
        """
        Helper to get full graph embeddings for evaluation (recommendation step).
        """
        with torch.no_grad():
            u_emb_0 = self.student_emb.weight
            i_emb_0 = self.course_proj(multimodal_features)
            e_0 = torch.cat([u_emb_0, i_emb_0], dim=0)
            
            e_1 = torch.sparse.mm(norm_adj, e_0)
            e_1 = F.leaky_relu(self.gcn1(e_1))
            
            e_2 = torch.sparse.mm(norm_adj, e_1)
            e_2 = F.leaky_relu(self.gcn2(e_2))
            
            num_students = self.student_emb.weight.shape[0]
            return e_2[:num_students], e_2[num_students:]
