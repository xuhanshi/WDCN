import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
import sys
import numpy as np
import yaml
from scipy.special import expit

def code_example():
    sys_num = len(sys.argv)
    if sys_num!=5:
        print(f"python {sys.argv[0]} train_data test_data parameter_file learn_log")
        sys.exit()

code_example()

def load_params(file_path):
    with open(file_path,"r") as file:
        params = yaml.safe_load(file)
    return params

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
params = load_params(sys.argv[3])
learn_log_file = sys.argv[4]
k = sys.argv[4]


epochs = params["epochs"]
batch_size = params["batch_size"]
lr = params["lr"]
#embedding_dim =  params["embedding_dim"]
deep_layers= params["deep_layers"]
cross_layers = params["cross_layers"]
weight = torch.tensor([params["weight"]], dtype=torch.float32).to(device)
num_experts = params.get("num_experts", 4)  # default 4
low_rank = params.get("low_rank", None)  # default input_dim/4
drop_rate = params.get("drop", 0.2)
mask_threshold = params.get("mask_threshold", 1e-4)  # Threshold for masking ineffective interactions

weight_decay = params.get("weight_decay", 1e-4)      # L2 regularization
patience = params.get("patience", 15)                # Early stopping patience
min_delta = params.get("min_delta", 1e-4)            # Min improvement to reset patience
lr_factor = params.get("lr_factor", 0.5)             # LR scheduler reduction factor
lr_patience = params.get("lr_patience", 5) 

class DataReader:
    def __init__(self, file_path):
        self.file_path = file_path

    def read_data(self):
        df = pd.read_csv(self.file_path,sep="\t")
        label = df.iloc[:, 0]
        features = df.iloc[:, 1:]
        return label, features


train_data = DataReader(sys.argv[1])
y_train, cont_train = train_data.read_data()

test_data = DataReader(sys.argv[2])
y_test, cont_test = test_data.read_data()

class WideAndDeepCrossDataset(Dataset):
    #def __init__(self, categorical_data, continuous_data, labels):
    def __init__(self, continuous_data, labels):
        self.continuous_data = torch.tensor(continuous_data.values, dtype=torch.float32)
        self.labels = torch.tensor(labels.values, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.continuous_data[idx], self.labels[idx]

train_dataset = WideAndDeepCrossDataset(cont_train, y_train)
test_dataset = WideAndDeepCrossDataset(cont_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

class DCNMixCrossLayer(nn.Module):

    def __init__(self, input_dim, num_experts, low_rank=None, mask_threshold=1e-4):
        super(DCNMixCrossLayer, self).__init__()
        self.input_dim = input_dim
        self.num_experts = num_experts
        self.mask_threshold = mask_threshold

        if low_rank is None:
            self.low_rank = max(1, input_dim // 4)
        else:
            self.low_rank = low_rank

        self.U_list = nn.ParameterList([
            nn.Parameter(torch.randn(self.input_dim, self.low_rank) / self.low_rank)
            for _ in range(num_experts)
        ])

        self.V_list = nn.ParameterList([
            nn.Parameter(torch.randn(self.input_dim, self.low_rank) / self.low_rank)
            for _ in range(num_experts)
        ])

        self.bias_list = nn.ParameterList([
            nn.Parameter(torch.zeros(self.input_dim))
            for _ in range(num_experts)
        ])

        self.gate = nn.Linear(input_dim, num_experts)

    def forward(self, x_0, x_l):
        batch_size = x_l.shape[0]

        gate_weights = torch.softmax(self.gate(x_l), dim=1)

        expert_outputs = []
        for i in range(self.num_experts):
            v_x = torch.matmul(x_l, self.V_list[i])  

            u_v_x = torch.matmul(v_x, self.U_list[i].t())  

            diagonal_weights = torch.sum(self.V_list[i] * self.U_list[i], dim=1)  
            diagonal_contribution = x_l * diagonal_weights.unsqueeze(0)  
            u_v_x = u_v_x - diagonal_contribution

            mask = torch.abs(u_v_x) >= self.mask_threshold
            u_v_x = u_v_x * mask.float()

            u_v_x_b = u_v_x + self.bias_list[i]

            expert_out = x_0 * u_v_x_b  # (batch_size, input_dim)
            expert_outputs.append(expert_out)

        expert_outputs = torch.stack(expert_outputs, dim=1)

        gate_weights = gate_weights.unsqueeze(2)

        weighted_expert_output = torch.sum(gate_weights * expert_outputs, dim=1)

        output = weighted_expert_output + x_l

        return output


class WideAndDeepCrossModel(nn.Module):
    def __init__(self, num_continuous, hidden_dim, cross_layers,  num_experts, low_rank, drop_rate, mask_threshold):
        super(WideAndDeepCrossModel, self).__init__()

        #self.embedding = nn.Embedding(3, embedding_dim)
        #self.embedding = nn.ModuleList([nn.Embedding(3, embedding_dim) for _ in range(num_continuous)])
        #self.embedding = nn.ModuleList([
        #    nn.Embedding(3, embedding_dim)
        #    for _ in range(num_continuous)
        #])
        #self.input_dim = num_continuous
        self.cross_layers = cross_layers
        #self.input_dim = embedding_dim * num_continuous + num_info
        self.input_dim = num_continuous

        self.dcn_mix_layers = nn.ModuleList([
            DCNMixCrossLayer(self.input_dim, num_experts, low_rank, mask_threshold)
            for _ in range(cross_layers)
        ])

        deep_net = []

        in_dim = self.input_dim
        for out_dim in hidden_dim:
            deep_net.append(nn.Linear(in_dim, out_dim))
            deep_net.append(nn.GELU())
            deep_net.append(nn.Dropout(p=drop_rate))
            in_dim = out_dim

        self.deep_network = nn.Sequential(*deep_net)
        self.wide_layer = nn.Linear(num_continuous, 1)
        self.output_layer = nn.Linear(1+self.input_dim+hidden_dim[-1], 1)

    def forward(self, x):

        #x_embedded = [emb(x[:, i].long()) for i, emb in enumerate(self.embedding)]
        #x_embedded = torch.cat(x_embedded, dim=1)

        x_combined = x

        x_0 = x_combined
        x_l = x_0
        for dcn_mix_layer in self.dcn_mix_layers:
            x_l = dcn_mix_layer(x_0, x_l)
        cross_out = x_l

        deep_input = x_combined
        deep_out = self.deep_network(deep_input)

        wide_input = x
        wide_out = self.wide_layer(wide_input)

        merge =torch.cat([cross_out,deep_out,wide_out],dim=1)
        output = (self.output_layer(merge)).squeeze()

        return output

num_continuous = cont_train.shape[1]

if low_rank is None:
    low_rank = max(1, num_continuous // 4)

model = WideAndDeepCrossModel(num_continuous, deep_layers, cross_layers, num_experts, low_rank, drop_rate, mask_threshold).to(device)

criterion = nn.BCEWithLogitsLoss(pos_weight=weight)
optimizer = optim.Adam(model.parameters(), lr=lr)

# 定义多个阈值
thresholds = [0.3, 0.4,0.41,0.42,0.43,0.44,0.45,0.46,0.47,0.48,0.49,0.5,0.51,0.52,0.53,0.54,0.55,0.56,0.57,0.58,0.59,0.6]

log_file = open(learn_log_file, "w")
header = "Epoch\tTrain_Loss\tTest_Loss\tThreshold\tROC_AUC\tPrecision\tRecall\tF1\tAcc"
log_file.write(header + "\n")

num_epochs = epochs
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for cont_data, labels in train_loader:
        cont_data = cont_data.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(cont_data)
        loss = criterion(outputs.view(-1), labels.view(-1))
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    train_loss = running_loss/len(train_loader)

    model.eval()

    all_outputs = []
    all_labels = []

    with torch.no_grad():
        for cont_data, labels in test_loader:
            cont_data = cont_data.to(device)
            labels = labels.to(device)

            outputs = model(cont_data)
            all_outputs.extend(outputs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    y_logits = np.array(all_outputs)
    y_true = np.array(all_labels)

    y_logits_tensor = torch.as_tensor(y_logits, dtype=torch.float32, device=device)
    y_true_tensor = torch.as_tensor(y_true, dtype=torch.float32, device=device)
    test_loss = criterion(y_logits_tensor.view(-1), y_true_tensor.view(-1)).item()

    y_prob = expit(y_logits)
    roc_auc = roc_auc_score(y_true, y_prob)

    with open(f"{k}.{epoch+1}.txt", "w") as f:
        f.write("True_Label\tY_Prob\n")
        for true_label, prob in zip(y_true, y_prob):
            f.write(f"{true_label}\t{prob}\n")

    torch.save(model.state_dict(), f"{k}.{epoch+1}.model")

    for thresh in thresholds:
        y_pred = (y_prob > thresh).astype(float)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        acc = accuracy_score(y_true, y_pred)

        log_line = f"{epoch+1}\t{train_loss:.4f}\t{test_loss:.4f}\t{thresh}\t{roc_auc:.4f}\t{precision:.4f}\t{recall:.4f}\t{f1:.4f}\t{acc:.4f}"
        log_file.write(log_line + "\n")

log_file.close()
