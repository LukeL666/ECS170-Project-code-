import time
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from local_code.base_class.method import method

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class GCN(nn.Module):
    def __init__(self, in_features, hidden_size, num_classes, dropout=0.5):
        super(GCN, self).__init__()
        self.gc1 = nn.Linear(in_features, hidden_size)
        self.gc2 = nn.Linear(hidden_size, num_classes)
        self.dropout = dropout

    def forward(self, x, adj):
        x = torch.spmm(adj, x)
        x = self.gc1(x)
        x = F.relu(x)
        x = F.dropout(x, self.dropout, training=self.training)
        x = torch.spmm(adj, x)
        x = self.gc2(x)
        return F.log_softmax(x, dim=1)


class Method_GCN(method):
    def __init__(self, mName="GCN", mDescription="GCN Node Classification",
                 in_features=None, num_classes=None, hidden_size=16,
                 epochs=200, lr=0.01, weight_decay=5e-4,
                 patience=50, select_by='val_loss'):
        self.method_name = mName
        self.method_description = mDescription
        self.data = None

        self.model = GCN(in_features, hidden_size, num_classes).to(DEVICE)
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.select_by = select_by

        self.history = {
            'train_loss': [],
            'val_acc': [],
            'val_loss': [],
            'best_epoch': None,
        }

    def run(self, train_data, test_data):
        self.method_start_time = time.time()

        adj = train_data['adj'].to(DEVICE)
        features = train_data['features'].to(DEVICE)
        labels = train_data['labels'].to(DEVICE)
        train_mask = train_data['train_mask'].to(DEVICE)
        val_mask = train_data['val_mask'].to(DEVICE)
        test_mask = test_data['test_mask'].to(DEVICE)

        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        criterion = nn.NLLLoss()

        best_score = float('inf') if self.select_by == 'val_loss' else -float('inf')
        best_model_wts = copy.deepcopy(self.model.state_dict())
        best_epoch = -1
        epochs_no_improve = 0

        print(f"--- Training {self.method_description} ---")
        print(f"Selection metric: {self.select_by}, patience: {self.patience}")
        t0 = time.time()

        for epoch in range(self.epochs):
            self.model.train()
            optimizer.zero_grad()
            out = self.model(features, adj)
            loss = criterion(out[train_mask], labels[train_mask])
            loss.backward()
            optimizer.step()

            self.model.eval()
            with torch.no_grad():
                out_eval = self.model(features, adj)
                val_pred = out_eval[val_mask].argmax(dim=1)
                val_acc = (val_pred == labels[val_mask]).float().mean().item()
                val_loss = criterion(out_eval[val_mask], labels[val_mask]).item()

            self.history['train_loss'].append(loss.item())
            self.history['val_acc'].append(val_acc)
            self.history['val_loss'].append(val_loss)

            if self.select_by == 'val_loss':
                improved = val_loss < best_score - 1e-6
                score = val_loss
            else:
                improved = val_acc > best_score + 1e-6
                score = val_acc

            if improved:
                best_score = score
                best_model_wts = copy.deepcopy(self.model.state_dict())
                best_epoch = epoch
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if (epoch + 1) % 20 == 0:
                print(
                    f"Epoch {epoch+1:03d} | Train Loss: {loss.item():.4f} | "
                    f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
                    f"Best Epoch: {best_epoch+1}"
                )

            if epochs_no_improve >= self.patience:
                print(
                    f"Early stopping at epoch {epoch+1} "
                    f"(no improvement for {self.patience} epochs). "
                    f"Best epoch: {best_epoch+1}"
                )
                break

        self.method_training_time = time.time() - t0
        self.history['best_epoch'] = best_epoch

        self.model.load_state_dict(best_model_wts)
        self.model.eval()
        with torch.no_grad():
            out_test = self.model(features, adj)
            test_preds = out_test[test_mask].argmax(dim=1).cpu().numpy()
            test_labels = labels[test_mask].cpu().numpy()

        self.method_stop_time = time.time()
        return test_preds, test_labels