import time
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from local_code.base_class.method import method

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class GCN(nn.Module):
    def __init__(self, in_features, hidden_size, num_classes, dropout=0.7):
        super(GCN, self).__init__()
        self.gc1 = nn.Linear(in_features, hidden_size)
        self.gc2 = nn.Linear(hidden_size, num_classes) 
        self.dropout = dropout

    def forward(self, x, adj):
        # Layer 1: Input -> Hidden
        x = torch.spmm(adj, x)
        x = self.gc1(x)
        x = F.relu(x)
        x = F.dropout(x, self.dropout, training=self.training)
        
        # Layer 2: Hidden -> Output
        x = torch.spmm(adj, x)
        x = self.gc2(x)
        
        return F.log_softmax(x, dim=1)

class Method_GCN(method):
    def __init__(self, mName="GCN", mDescription="GCN Node Classification", 
                 in_features=None, num_classes=None, hidden_size=16, epochs=200, lr=0.01, weight_decay=5e-4):
        self.method_name = mName
        self.method_description = mDescription
        self.data = None
        
        self.model = GCN(in_features, hidden_size, num_classes).to(DEVICE)
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        
        self.history = {'train_loss': [], 'val_acc': []}

    def run(self, train_data, test_data):
        self.method_start_time = time.time()
        
        adj, features, labels = train_data['adj'].to(DEVICE), train_data['features'].to(DEVICE), train_data['labels'].to(DEVICE)
        train_mask, val_mask = train_data['train_mask'].to(DEVICE), train_data['val_mask'].to(DEVICE)
        test_mask = test_data['test_mask'].to(DEVICE)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        criterion = nn.NLLLoss()

        best_val_acc, best_model_wts = 0.0, copy.deepcopy(self.model.state_dict())
        
        print(f"--- Training {self.method_description} ---")
        t0 = time.time()
        
        for epoch in range(self.epochs):
            self.model.train()
            optimizer.zero_grad()
            
            # Forward pass
            out = self.model(features, adj)
            
            loss = criterion(out[train_mask], labels[train_mask])
            loss.backward()
            optimizer.step()
            
            self.model.eval()
            with torch.no_grad():
                out_eval = self.model(features, adj)
                val_pred = out_eval[val_mask].argmax(dim=1)
                val_acc = (val_pred == labels[val_mask]).float().mean().item()
                
            self.history['train_loss'].append(loss.item())
            self.history['val_acc'].append(val_acc)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_wts = copy.deepcopy(self.model.state_dict())
            
            if (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch+1:03d} | Loss: {loss.item():.4f} | Val Acc: {val_acc:.4f}")

        self.method_training_time = time.time() - t0
        
        self.model.load_state_dict(best_model_wts)
        self.model.eval()
        with torch.no_grad():
            out_test = self.model(features, adj)
            test_preds = out_test[test_mask].argmax(dim=1).cpu().numpy()
            test_labels = labels[test_mask].cpu().numpy()
            
        self.method_stop_time = time.time()
        
        return test_preds, test_labels