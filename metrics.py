from sklearn.svm import SVC
import torch
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import confusion_matrix
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import random
import matplotlib.pyplot as plt
import seaborn as sns
import torch.nn as nn
import torch.optim as optim
from torch.nn import functional as F

# from error_propagation import Complex


"""attack"""


def cm_score(estimator, X, y):
    y_pred = estimator.predict(X)
    cnf_matrix = confusion_matrix(y, y_pred)

    FP = cnf_matrix[0][1]
    FN = cnf_matrix[1][0]
    TP = cnf_matrix[0][0]
    TN = cnf_matrix[1][1]

    # Sensitivity, hit rate, recall, or true positive rate
    TPR = TP / (TP + FN)
    # Specificity or true negative rate
    TNR = TN / (TN + FP)
    # Precision or positive predictive value
    PPV = TP / (TP + FP)
    # Negative predictive value
    NPV = TN / (TN + FN)
    # Fall out or false positive rate
    FPR = FP / (FP + TN)
    # False negative rate
    FNR = FN / (TP + FN)
    # False discovery rate
    FDR = FP / (TP + FP)

    # Overall accuracy
    ACC = (TP + TN) / (TP + FP + FN + TN)
    # print (f"FPR:{FPR:.2f}, FNR:{FNR:.2f}, FP{FP:.2f}, TN{TN:.2f}, TP{TP:.2f}, FN{FN:.2f}")
    return ACC


def evaluate_attack_model(sample_loss, members, n_splits=5, random_state=None):
    """Computes the cross-validation score of a membership inference attack.
    Args:
      sample_loss : array_like of shape (n,).
        objective function evaluated on n samples.
      members : array_like of shape (n,),
        whether a sample was used for training.
      n_splits: int
        number of splits to use in the cross-validation.
      random_state: int, RandomState instance or None, default=None
        random state to use in cross-validation splitting.
    Returns:
      score : array_like of size (n_splits,)
    """
    unique_members = np.unique(members)
    if not np.all(unique_members == np.array([0, 1])):
        raise ValueError("members should only have 0 and 1s")

    attack_model = LogisticRegression()
    cv = StratifiedShuffleSplit(n_splits=n_splits, random_state=random_state)
    return cross_val_score(attack_model, sample_loss, members, cv=cv, scoring=cm_score)


'''
def membership_inference_attack(device, model, t_loader, f_loader, seed):
    # fgt_cls = list(np.unique(f_loader.dataset.targets))
    # indices = [i in fgt_cls for i in t_loader.dataset.targets]
    # t_loader.dataset.data = t_loader.dataset.data[indices]
    # t_loader.dataset.targets = t_loader.dataset.targets[indices]
    cr = nn.CrossEntropyLoss(reduction="none")
    test_losses = []
    forget_losses = []
    model.eval()
    mult = 1
    # mult = 0.5 if args.lossfn=='mse' else 1
    dataloader = torch.utils.data.DataLoader(
        t_loader.dataset, batch_size=128, shuffle=False
    )
    for batch_idx, (data, target) in enumerate(dataloader):
        data, target = data.to(device), target.to(device)
        # if args.lossfn == 'mse':
        #    target=(2*target-1)
        #    target = target.type(torch.cuda.FloatTensor).unsqueeze(1)
        # if 'mnist' in args.dataset:
        #    data=data.view(data.shape[0],-1)
        output = model(data)
        loss = mult * cr(output, target)
        test_losses = test_losses + list(loss.cpu().detach().numpy())
    del dataloader
    dataloader = torch.utils.data.DataLoader(
        f_loader.dataset, batch_size=128, shuffle=False
    )
    for batch_idx, (data, target) in enumerate(dataloader):
        data, target = data.to(device), target.to(device)
        # if args.lossfn == 'mse':
        #    target=(2*target-1)
        #    target = target.type(torch.cuda.FloatTensor).unsqueeze(1)
        # if 'mnist' in args.dataset:
        #    data=data.view(data.shape[0],-1)
        output = model(data)
        loss = mult * cr(output, target)
        forget_losses = forget_losses + list(loss.cpu().detach().numpy())
    del dataloader

    np.random.seed(seed)
    random.seed(seed)
    if len(forget_losses) > len(test_losses):
        forget_losses = list(random.sample(forget_losses, len(test_losses)))
    elif len(test_losses) > len(forget_losses):
        test_losses = list(random.sample(test_losses, len(forget_losses)))

    """
    sns.displot(np.array(test_losses), kde=False, norm_hist=False, rug=False, label='test-loss', ax=plt)
    sns.displot(np.array(forget_losses), kde=False, norm_hist=False, rug=False, label='forget-loss', ax=plt)
    plt.legend(prop={'size': 14})
    plt.tick_params(labelsize=12)
    plt.title("loss histograms",size=18)
    plt.xlabel('loss values',size=14)
    plt.show()
    """
    # print (np.max(test_losses), np.min(test_losses))
    # print (np.max(forget_losses), np.min(forget_losses))

    test_labels = [0] * len(test_losses)
    forget_labels = [1] * len(forget_losses)
    features = np.array(test_losses + forget_losses).reshape(-1, 1)
    labels = np.array(test_labels + forget_labels).reshape(-1)
    features = np.clip(features, -100, 100)
    score = 100.0 * evaluate_attack_model(
        features, labels, n_splits=5, random_state=seed
    )

    return score
'''


def extract_model_features(device, model, data_loader, layer_name="penultimate"):
    """Extract features from a specific layer of the model.

    Args:
        device: torch device
        model: PyTorch model
        data_loader: DataLoader containing the data
        layer_name: Name of the layer to extract features from ('penultimate', 'last_conv', 'all_layers')

    Returns:
        features: numpy array of extracted features
    """
    model.eval()
    features = []

    # Hook to capture features from the specified layer
    def hook_fn(module, input, output):
        # Flatten the output to 2D (batch_size, features)
        if len(output.shape) > 2:
            output = output.view(output.size(0), -1)
        features.append(output.cpu().detach().numpy())

    # Register hooks based on layer_name
    hooks = []
    if layer_name == "penultimate":
        # Find the penultimate layer (second to last)
        layers = list(model.children())
        if len(layers) >= 2:
            # Register hook on the second to last layer
            hook = layers[-2].register_forward_hook(hook_fn)
            hooks.append(hook)
        else:
            # If model has only one layer, use it
            hook = layers[-1].register_forward_hook(hook_fn)
            hooks.append(hook)
    elif layer_name == "last_conv":
        # Find the last convolutional layer
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Conv1d)):
                last_conv_name = name
        if "last_conv_name" in locals():
            for name, module in model.named_modules():
                if name == last_conv_name:
                    hook = module.register_forward_hook(hook_fn)
                    hooks.append(hook)
                    break
    elif layer_name == "all_layers":
        # Register hooks on all linear/conv layers
        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d, nn.Conv1d)):
                hook = module.register_forward_hook(hook_fn)
                hooks.append(hook)

    # Extract features
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(data_loader):
            data = data.to(device)
            _ = model(data)

    # Remove hooks
    for hook in hooks:
        hook.remove()

    # Concatenate all features
    if features:
        if layer_name == "all_layers":
            # For multiple layers, concatenate features from all layers
            all_features = []
            for layer_features in features:
                all_features.append(layer_features)
            return np.concatenate(all_features, axis=1)
        else:
            return np.concatenate(features, axis=0)
    else:
        # Fallback: extract features from the last layer before classification
        return extract_fallback_features(device, model, data_loader)


def extract_fallback_features(device, model, data_loader):
    """Fallback method to extract features when hooks fail."""
    model.eval()
    features = []

    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(data_loader):
            data = data.to(device)

            # Try to get features by removing the last layer
            if hasattr(model, "features"):
                # For models with a 'features' attribute (like some pretrained models)
                feat = model.features(data)
                feat = feat.view(feat.size(0), -1)
                features.append(feat.cpu().detach().numpy())
            else:
                # For other models, try to access the penultimate layer
                try:
                    # Get all layers except the last one
                    layers = list(model.children())
                    if len(layers) > 1:
                        # Forward through all layers except the last
                        x = data
                        for layer in layers[:-1]:
                            x = layer(x)
                        x = x.view(x.size(0), -1)
                        features.append(x.cpu().detach().numpy())
                    else:
                        # If only one layer, use the full model output
                        output = model(data)
                        features.append(output.cpu().detach().numpy())
                except:
                    # Last resort: use the full model output
                    output = model(data)
                    features.append(output.cpu().detach().numpy())

    return np.concatenate(features, axis=0)


def membership_inference_attack(
    device,
    model,
    t_loader,
    f_loader,
    seed,
    layer_name="penultimate",
    use_pca=True,
    n_components=50,
    normalize_features=True,
):
    """Membership Inference Attack using model features instead of loss.

    Args:
        device: torch device
        model: PyTorch model
        t_loader: DataLoader for test data (non-members)
        f_loader: DataLoader for forget data (members)
        seed: random seed for reproducibility
        layer_name: which layer to extract features from ('penultimate', 'last_conv', 'all_layers')
        use_pca: whether to apply PCA dimensionality reduction
        n_components: number of PCA components to keep
        normalize_features: whether to normalize features using StandardScaler

    Returns:
        score: MIA attack success rate (0-100)
    """
    # Set random seeds
    np.random.seed(seed)
    random.seed(seed)

    # Extract features from test data (non-members)
    print(f"Extracting features from test data using layer: {layer_name}")
    test_features = extract_model_features(device, model, t_loader, layer_name)

    # Extract features from forget data (members)
    print(f"Extracting features from forget data using layer: {layer_name}")
    forget_features = extract_model_features(device, model, f_loader, layer_name)

    print(f"Test features shape: {test_features.shape}")
    print(f"Forget features shape: {forget_features.shape}")

    # Balance the datasets
    if len(forget_features) > len(test_features):
        indices = np.random.choice(
            len(forget_features), len(test_features), replace=False
        )
        forget_features = forget_features[indices]
    elif len(test_features) > len(forget_features):
        indices = np.random.choice(
            len(test_features), len(forget_features), replace=False
        )
        test_features = test_features[indices]

    # Combine features and create labels
    # 0 = non-member (test), 1 = member (forget)
    features = np.vstack([test_features, forget_features])
    labels = np.concatenate(
        [np.zeros(len(test_features)), np.ones(len(forget_features))]
    )

    print(f"Combined features shape: {features.shape}")
    print(f"Labels shape: {labels.shape}")

    # Normalize features if requested
    if normalize_features:
        scaler = StandardScaler()
        features = scaler.fit_transform(features)
        print("Features normalized using StandardScaler")

    # Apply PCA if requested
    if use_pca and features.shape[1] > n_components:
        pca = PCA(n_components=n_components, random_state=seed)
        features = pca.fit_transform(features)
        print(f"Applied PCA, reduced to {n_components} components")
        print(f"Explained variance ratio: {pca.explained_variance_ratio_.sum():.3f}")

    # Clip extreme values to prevent numerical issues
    features = np.clip(features, -100, 100)

    # Evaluate the attack model
    scores = evaluate_attack_model(features, labels, n_splits=5, random_state=seed)

    # Return mean score multiplied by 100
    score = 100.0 * np.mean(scores)

    return score


def membership_inference_attack_features_ensemble(
    device,
    model,
    t_loader,
    f_loader,
    seed,
    layer_names=["penultimate", "last_conv"],
    use_pca=True,
    n_components=50,
):
    """Ensemble MIA using features from multiple layers.

    Args:
        device: torch device
        model: PyTorch model
        t_loader: DataLoader for test data (non-members)
        f_loader: DataLoader for forget data (members)
        seed: random seed for reproducibility
        layer_names: list of layer names to extract features from
        use_pca: whether to apply PCA dimensionality reduction
        n_components: number of PCA components to keep per layer

    Returns:
        score: MIA attack success rate (0-100)
    """
    # Set random seeds
    np.random.seed(seed)
    random.seed(seed)

    all_test_features = []
    all_forget_features = []

    # Extract features from each layer
    for layer_name in layer_names:
        print(f"Extracting features from layer: {layer_name}")

        # Extract features from test data
        test_features = extract_model_features(device, model, t_loader, layer_name)

        # Extract features from forget data
        forget_features = extract_model_features(device, model, f_loader, layer_name)

        # Normalize features
        scaler = StandardScaler()
        test_features = scaler.fit_transform(test_features)
        forget_features = scaler.transform(forget_features)

        # Apply PCA if requested
        if use_pca and test_features.shape[1] > n_components:
            pca = PCA(n_components=n_components, random_state=seed)
            test_features = pca.fit_transform(test_features)
            forget_features = pca.transform(forget_features)

        all_test_features.append(test_features)
        all_forget_features.append(forget_features)

    # Concatenate features from all layers
    test_features_combined = np.concatenate(all_test_features, axis=1)
    forget_features_combined = np.concatenate(all_forget_features, axis=1)

    print(f"Combined test features shape: {test_features_combined.shape}")
    print(f"Combined forget features shape: {forget_features_combined.shape}")

    # Balance the datasets
    if len(forget_features_combined) > len(test_features_combined):
        indices = np.random.choice(
            len(forget_features_combined), len(test_features_combined), replace=False
        )
        forget_features_combined = forget_features_combined[indices]
    elif len(test_features_combined) > len(forget_features_combined):
        indices = np.random.choice(
            len(test_features_combined), len(forget_features_combined), replace=False
        )
        test_features_combined = test_features_combined[indices]

    # Combine features and create labels
    features = np.vstack([test_features_combined, forget_features_combined])
    labels = np.concatenate(
        [np.zeros(len(test_features_combined)), np.ones(len(forget_features_combined))]
    )

    # Clip extreme values
    features = np.clip(features, -100, 100)

    # Evaluate the attack model
    scores = evaluate_attack_model(features, labels, n_splits=5, random_state=seed)

    # Return mean score multiplied by 100
    score = 100.0 * np.mean(scores)

    return score


"""from 《Zero-Shot Machine Unlearning》
def entropy(p, dim = -1, keepdim = False):
    #计算给定概率分布 p 的熵值。熵是衡量不确定性的一个指标，在这里用来量化预测概率分布的不确定性
    return -torch.where(p > 0, p * p.log(), p.new([0.0])).sum(dim=dim, keepdim=keepdim)


def collect_prob(data_loader, model):   
    data_loader = torch.utils.data.DataLoader(data_loader.dataset, batch_size=1, shuffle=False, num_workers = 32, prefetch_factor = 10)
    prob = []
    with torch.no_grad():
        for batch in data_loader:
            batch = [tensor.to(next(model.parameters()).device) for tensor in batch]
            data, _, target = batch
            output = model(data)
            prob.append(F.softmax(output, dim=-1).data)
    return torch.cat(prob)


def get_membership_attack_data(retain_loader, forget_loader, test_loader, model):    
    retain_prob = collect_prob(retain_loader, model)
    forget_prob = collect_prob(forget_loader, model)
    test_prob = collect_prob(test_loader, model)
    
    # 正样本：保留集和测试集的概率分布的熵值，标签为1（表示这些样本属于模型的训练集）。
    X_r = torch.cat([entropy(retain_prob), entropy(test_prob)]).cpu().numpy().reshape(-1, 1)
    Y_r = np.concatenate([np.ones(len(retain_prob)), np.zeros(len(test_prob))])
    # 负样本：遗忘集的概率分布的熵值，标签为0（表示这些样本不属于模型的训练集）。
    X_f = entropy(forget_prob).cpu().numpy().reshape(-1, 1)
    Y_f = np.concatenate([np.ones(len(forget_prob))])    
    return X_f, Y_f, X_r, Y_r


def get_membership_attack_prob(retain_loader, forget_loader, test_loader, model):
    # 调用 get_membership_attack_data 函数获取训练数据。
    X_f, Y_f, X_r, Y_r = get_membership_attack_data(retain_loader, forget_loader, test_loader, model)
    # 使用支持向量机（SVM）分类器对成员资格推断数据进行训练，并评估其性能。
    clf = SVC(C=3, gamma='auto', kernel='rbf')
    #clf = LogisticRegression(class_weight='balanced',solver='lbfgs',multi_class='multinomial')
    clf.fit(X_r, Y_r)
    # 使用分类器对遗忘集的概率分布的熵值进行预测。
    results = clf.predict(X_f)
    # 返回预测结果的平均值，这代表了攻击成功的概率。
    return results.mean()
"""


"""time"""


def accuracy(outputs, labels):
    _, preds = torch.max(outputs, dim=1)
    return torch.tensor(torch.sum(preds == labels).item() / len(preds))


@torch.no_grad()
def validation_epoch_end(model, outputs):
    batch_losses = [x["Loss"] for x in outputs]
    epoch_loss = torch.stack(batch_losses).mean()  # Combine losses
    batch_accs = [x["Acc"] for x in outputs]
    epoch_acc = torch.stack(batch_accs).mean()  # Combine accuracies
    return {"Loss": epoch_loss.item(), "Acc": epoch_acc.item()}


def validation_step(model, batch, device):
    images, labels = batch
    images, labels = images.to(device), labels.to(device)
    out = model(images)  # Generate predictions
    loss = F.cross_entropy(out, labels)  # Calculate loss
    acc = accuracy(out, labels)  # Calculate accuracy
    return {"Loss": loss.detach(), "Acc": acc}


def evaluate(model, val_loader, device="cuda"):
    model.eval()
    outputs = [validation_step(model, batch, device) for batch in val_loader]
    return validation_epoch_end(model, outputs)


def relearn_time(device, model, train_loader, test_forget_loader, reqAcc, lr):
    # measuring relearn time for gold standard model
    rltime = 0
    curr_Acc = 0
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # we will try the relearning step till 4 epochs.
    for epoch in range(100):
        for batch in train_loader:
            model.train()
            images, labels = batch
            images, labels = images.to(device), labels.to(device)
            out = model(images)  # Generate predictions
            loss = F.cross_entropy(out, labels)  # Calculate loss
            loss.backward()

            optimizer.step()
            optimizer.zero_grad()
            model.eval()
            history = [evaluate(model, test_forget_loader)]
            curr_Acc = history[0]["Acc"] * 100
            # print(curr_Acc, sep=',')

            rltime += 1
            if curr_Acc >= reqAcc:
                break

        if curr_Acc >= reqAcc:
            break

    return rltime


def ain(
    device,
    model,
    gold_model,
    train_loader,
    test_forget_loader,
    AccForget,
    batch_size=256,
    error_range=0.05,
    lr=0.001,
):

    # measuring performance of fully trained model on forget class
    """
    forget_valid_dl = DataLoader(test_forget_dataloader, batch_size)
    history = [evaluate(full_model, forget_valid_dl)]
    AccForget = history[0]["Acc"] * 100
    print("Accuracy of fully trained model on forget set is: {}".format(AccForget))

    retain_valid_dl = DataLoader(val_retain, batch_size)
    history = [evaluate(full_model, retain_valid_dl)]
    AccRetain = history[0]["Acc"]*100
    print("Accuracy of fully trained model on retain set is: {}".format(AccRetain))

    history = [evaluate(model, forget_valid_dl)]
    AccForget_Fmodel = history[0]["Acc"]*100
    print("Accuracy of forget model on forget set is: {}".format(AccForget_Fmodel))

    history = [evaluate(model, retain_valid_dl)]
    AccRetain_Fmodel = history[0]["Acc"]*100
    print("Accuracy of forget model on retain set is: {}".format(AccRetain_Fmodel))

    history = [evaluate(gold_model, forget_valid_dl)]
    AccForget_Gmodel = history[0]["Acc"]*100
    print("Accuracy of gold model on forget set is: {}".format(AccForget_Gmodel))

    history = [evaluate(gold_model, retain_valid_dl)]
    AccRetain_Gmodel = history[0]["Acc"]*100
    print("Accuracy of gold model on retain set is: {}".format(AccRetain_Gmodel))
    """
    reqAccF = (1 - error_range) * AccForget
    # print("Desired Accuracy for retrain time with error range {} is {}".format(error_range, reqAccF))

    rltime_gold = relearn_time(
        device, gold_model, train_loader, test_forget_loader, reqAccF, lr=lr
    )
    # print("Relearning time for Gold Standard Model is {}".format(rltime_gold))

    rltime_forget = relearn_time(
        device, model, train_loader, test_forget_loader, reqAccF, lr=lr
    )
    # print("Relearning time for Forget Model is {}".format(rltime_forget))

    rl_coeff = rltime_forget / rltime_gold
    # print("AIN = {}".format(rl_coeff))

    return rl_coeff


# 假设已有的评价函数，用于计算模型在给定数据集上的准确率
def evaluate_accuracy(model, data_loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in data_loader:
            outputs = model(inputs)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total if total > 0 else 0


# 1. RT指标：计算重训练中，忘记模型达到源模型准确率所需的 epoch 数
def calculate_rt(
    device,
    unlearned_model,
    train_loader,
    test_forget_loader,
    AccForget,
    max_epochs=100,
    lr=0.001,
):
    """
    计算Retrain Time指标
    :param unlearned_model: 未学习模型
    :param source_model: 源模型（原始模型）
    :param train_loader: 训练数据加载器（500个随机样本）
    :param source_acc: 源模型准确率
    :param max_epochs: 最大训练轮数
    :return: (达到的epoch数, 最终准确率)
    """
    unlearned_model = unlearned_model.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(unlearned_model.parameters(), lr=lr)

    best_rt = max_epochs
    for epoch in range(max_epochs):
        # 训练循环
        unlearned_model.train()
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = unlearned_model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        # 评估准确率
        unlearned_model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in test_forget_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = unlearned_model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()

        acc = 100 * correct / total
        # print("acc", acc )
        # print("AccForget", AccForget)
        if acc >= AccForget:
            return epoch + 1  # 返回达到的epoch数
    return max_epochs  # 未达到时返回最大值


# 2. Weight Distance指标：计算原始模型和忘记模型各层权重之间的 L2 距离
def compute_weight_distance(model1, model2):
    # distances = {}
    total_distance = 0.0
    # 保证两个模型参数顺序一致（假设模型结构完全相同）
    for (name1, param1), (name2, param2) in zip(
        model1.named_parameters(), model2.named_parameters()
    ):
        if param1.requires_grad and param2.requires_grad:
            layer_dist = torch.norm(param1 - param2, p=2).item()
            # distances[name1] = layer_dist
            total_distance += layer_dist
            # print(f"Layer {name1} 距离: {layer_dist:.4f}")
    return total_distance


# 2. Weight Distance指标：计算原始模型和忘记模型各层权重之间的 L2 距离
def compute_weight_distance(model1, model2, verbose=False, exclude_non_trainable=True):
    """
    Compute L2 distance between two models' parameters.

    Args:
        model1: First model
        model2: Second model
        verbose: Whether to print detailed layer distances
        exclude_non_trainable: If True, exclude non-trainable parameters (running_mean, running_var, num_batches_tracked)

    Returns:
        float: Total L2 distance between all parameters
    """
    try:
        # Validate inputs
        if model1 is None or model2 is None:
            print("Warning: One or both models are None, returning distance=0.0")
            return 0.0

        # Get parameters from both models
        params1 = list(model1.named_parameters())
        params2 = list(model2.named_parameters())

        # Check if models have the same number of parameters
        if len(params1) != len(params2):
            print(
                f"Warning: Models have different number of parameters ({len(params1)} vs {len(params2)}), returning distance=0.0"
            )
            return 0.0

        total_distance = 0.0
        layer_distances = {}
        processed_params = 0
        skipped_params = 0

        # Calculate distance for each parameter layer
        for (name1, param1), (name2, param2) in zip(params1, params2):
            # Validate parameter names match
            if name1 != name2:
                print(
                    f"Warning: Parameter names don't match: {name1} vs {name2}, returning distance=0.0"
                )
                return 0.0

            # Check parameter shapes match
            if param1.shape != param2.shape:
                print(
                    f"Warning: Parameter shapes don't match for {name1}: {param1.shape} vs {param2.shape}, returning distance=0.0"
                )
                return 0.0

            # Skip non-float parameters (like num_batches_tracked in BatchNorm)
            if not param1.is_floating_point() or not param2.is_floating_point():
                if verbose:
                    print(f"Skipping non-float parameter: {name1}")
                skipped_params += 1
                continue

            # Skip non-trainable parameters if requested
            if exclude_non_trainable:
                # Common non-trainable parameter names in PyTorch models
                non_trainable_suffixes = [
                    "running_mean",
                    "running_var",
                    "num_batches_tracked",
                ]
                if any(name1.endswith(suffix) for suffix in non_trainable_suffixes):
                    if verbose:
                        print(f"Skipping non-trainable parameter: {name1}")
                    skipped_params += 1
                    continue

            # Handle different devices by moving to CPU for comparison
            try:
                # Try direct comparison first
                layer_dist = torch.norm(param1 - param2, p=2).item()
            except RuntimeError as e:
                if "same device" in str(e):
                    # Move both parameters to CPU for comparison
                    param1_cpu = param1.cpu()
                    param2_cpu = param2.cpu()
                    layer_dist = torch.norm(param1_cpu - param2_cpu, p=2).item()
                else:
                    print(f"Error computing distance for layer {name1}: {e}")
                    return 0.0

            layer_distances[name1] = layer_dist
            total_distance += layer_dist
            processed_params += 1

            if verbose:
                print(f"Layer {name1}: distance={layer_dist:.6f}")

        if verbose:
            print(f"Total weight distance: {total_distance:.6f}")
            print(
                f"Processed {processed_params} parameters, skipped {skipped_params} parameters"
            )

        return total_distance

    except Exception as e:
        print(f"Error in compute_weight_distance: {e}")
        return 0.0


# 3. Prediction Distribution on Forget Class：统计忘记数据上预测分布
def analyze_prediction_distribution(device, model, test_retain_loader):
    """
    分析模型在 forget_loader（忘记数据）上的预测分布。

    参数：
        model: 待分析的模型
        forget_loader: 包含忘记数据的 dataloader，数据集中的标签可用于过滤或仅作为对比

    返回：
        一个字典，键为预测类别，值为该类别出现的次数
    """
    model = model.to(device)
    model.eval()
    all_preds = []
    with torch.no_grad():
        for inputs, _ in test_retain_loader:
            outputs = model(inputs.to(device))
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
    unique, counts = np.unique(all_preds, return_counts=True)
    distribution = dict(zip(unique, counts))
    # print("预测分布: ", distribution)
    return distribution


def AUS(a_t, a_or, a_f, mode):
    if mode == "HR":
        # aus=(Complex(1, 0) - (a_or - a_t)) / (Complex(1, 0) + abs(a_f-a_t))
        # aus=(1.0 - (a_or/100. - a_t/100.)) / (1.0 + abs(a_f/100.-a_t/100.))
        raise NotImplementedError("AUS is not implemented for HR mode")
    else:
        aus = (1.0 - (a_or / 100.0 - a_t / 100.0)) / (1.0 + abs(a_f / 100.0))
    return aus


def H_mean(acc_retain, acc_forget_before, acc_forget_after):
    # on test set
    drop_forget = acc_forget_before - acc_forget_after
    return 2 * acc_retain * drop_forget / (acc_retain + drop_forget)
