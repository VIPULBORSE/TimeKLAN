import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# ==========================================
# PHASE 1: The Core Math (Fixed Dimensions)
# ==========================================

def b_splines(x, grid, k=3):
    # 1. Expand x to (Batch, Input_Dim, 1)
    x = x.unsqueeze(-1)
    
    # FIX: Ensure grid is 3D for broadcasting
    if grid.dim() == 2:
        grid = grid.unsqueeze(0)
    
    # 2. Base case: Degree 0
    value = (x >= grid[:, :, :-1]) & (x < grid[:, :, 1:])
    value = value.float()

    # 3. Recursion: Build up to Degree k
    for i in range(1, k + 1):
        left_denom = grid[:, :, i:-1] - grid[:, :, :-(i + 1)]
        right_denom = grid[:, :, i + 1:] - grid[:, :, 1:-i]
        
        left_denom = torch.where(left_denom == 0, torch.ones_like(left_denom), left_denom)
        right_denom = torch.where(right_denom == 0, torch.ones_like(right_denom), right_denom)

        left_term = (x - grid[:, :, :-(i + 1)]) / left_denom * value[:, :, :-1]
        right_term = (grid[:, :, i + 1:] - x) / right_denom * value[:, :, 1:]
        
        value = left_term + right_term

    return value

class KANLayer(nn.Module):
    def __init__(self, input_dim, output_dim, grid_size=5, k=3):
        super(KANLayer, self).__init__()
        self.grid_size = grid_size
        self.k = k
        self.input_dim = input_dim
        self.output_dim = output_dim

        step = 2.0 / grid_size
        self.register_buffer('grid', torch.arange(-k, grid_size + k + 1).float() * step - 1.0)
        self.grid = self.grid.unsqueeze(0).expand(input_dim, -1)

        self.coeffs = nn.Parameter(torch.randn(output_dim, input_dim, grid_size + k) * 0.1)

    def forward(self, x):
        splines = b_splines(x, self.grid, self.k)
        y = torch.einsum('bis,ois->bo', splines, self.coeffs)
        return y


# ==========================================
# PHASE 2: The Time Series Model
# ==========================================

class KANTimeSeriesModel(nn.Module):
    def __init__(self, input_features, seq_len, hidden_dim=16, output_dim=1):
        super(KANTimeSeriesModel, self).__init__()
        self.flat_input_dim = input_features * seq_len
        self.kan1 = KANLayer(input_dim=self.flat_input_dim, output_dim=hidden_dim)
        self.kan2 = KANLayer(input_dim=hidden_dim, output_dim=output_dim)

    def forward(self, x):
        batch_size = x.shape[0]
        x_flat = x.view(batch_size, -1)
        hidden = self.kan1(x_flat)
        output = self.kan2(hidden)
        return output


# ==========================================
# PHASE 3: TRAINING (The "Learning" Part)
# ==========================================

if __name__ == "__main__":
    print("\n" + "="*40)
    print("      KAN TRAINING SESSION      ")
    print("="*40 + "\n")

    # 1. Generate Synthetic Data
    # Pattern: If the MEAN of the sequence is positive -> FRAUD (1)
    #          If the MEAN of the sequence is negative -> SAFE (0)
    print("[Setup] Generating 1,000 synthetic transactions...")
    X_train = torch.randn(1000, 10, 5) # 1000 samples, 10 days, 5 features
    Y_train = (X_train.mean(dim=(1,2)) > 0).float().unsqueeze(1) 
    
    print(f"   [OK] Data Ready. Training on {len(X_train)} samples.")

    # 2. Setup Model & Optimizer
    model = KANTimeSeriesModel(input_features=5, seq_len=10, output_dim=1)
    optimizer = optim.Adam(model.parameters(), lr=0.01) # Learning Rate
    criterion = nn.MSELoss() 

    print("[Start] Training for 100 Epochs...")
    
    # 3. Training Loop
    for epoch in range(1, 101):
        # A. Clear gradients
        optimizer.zero_grad()
        
        # B. Forward Pass
        predictions = model(X_train)
        
        # C. Calculate Loss
        loss = criterion(predictions, Y_train)
        
        # D. Backpropagation
        loss.backward()
        optimizer.step()
        
        # Print progress
        if epoch % 10 == 0:
            print(f"   Epoch {epoch:3d} | Loss: {loss.item():.6f}")

    print("\n" + "="*40)
    print("      TRAINING COMPLETE      ")
    print("="*40)
    print("Check the Loss above:")
    print(" - Start Loss: ~0.25 (Guessing)")
    print(" - End Loss:   < 0.10 (Learned!)")