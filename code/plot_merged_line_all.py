"""Percentage-sweep figure: metric against percentage of a gene class (0.1-0.9%
and 1-10%), one line per gene class, with whole-class baselines. Reads the
sweep CSVs under Plots/. Called by make_all_merged_plots.py.
"""
import numpy as np
import pandas as pd

dataset = 'pbmc10k_celltypist_labels'
num_samples = 10695

train_test_sep = False
if train_test_sep:
    test_dataset = 'Qian_2020'
    test_num_samples = 15445


num_classes = 9

include_fs = False
num_fs = None

num_hvgs =  1000
num_nonhvgs = 32538
num_hk = 2148
num_ucs = 143

model = 'RF'

# optional non-interactive overrides, e.g.:
import os
dataset = os.environ.get('PLOT_DATASET', dataset)
model = os.environ.get('PLOT_MODEL', model)
num_samples = int(os.environ.get('PLOT_NUM_SAMPLES', num_samples))
num_classes = int(os.environ.get('PLOT_NUM_CLASSES', num_classes))
num_hvgs = int(os.environ.get('PLOT_NUM_HVGS', num_hvgs))
num_nonhvgs = int(os.environ.get('PLOT_NUM_NONHVGS', num_nonhvgs))
num_hk = int(os.environ.get('PLOT_NUM_HK', num_hk))
num_ucs = int(os.environ.get('PLOT_NUM_UCS', num_ucs))
_metric_override = os.environ.get('PLOT_METRIC')

if os.environ.get('PLOT_NONINTERACTIVE'):
    check_num = ''
else:
    check_num = input('Have you verified the numbers above for num_samples, num_features, num_classes, num_fs, num_hvgs, num_nonhvgs, num_ucs, num_hk? (Press Enter to continue)')
if check_num.strip() != "":
    print("Please verify the numbers and press Enter to continue.")
else:
    print("Numbers verified. Continuing with the code execution.")

if train_test_sep: 
    print("Using separate train-test split for evaluation.")
    hvg_100pct = pd.read_csv(f"Plots/{dataset}/test_{test_dataset}/RF_train_test_sep/hvgs/{dataset}_RF_20runs_random_features_100pct_hvgs_extended_results.csv")
    nonhvg_100pct = pd.read_csv(f"Plots/{dataset}/test_{test_dataset}/RF_train_test_sep/non_hvgs/{dataset}_RF_20runs_random_features_100pct_non_hvgs_extended_results.csv")
    hk_100pct = pd.read_csv(f"Plots/{dataset}/test_{test_dataset}/RF_train_test_sep/hk_genes/{dataset}_RF_20runs_random_features_100pct_hk_genes_extended_results.csv")
    uc_100pct = pd.read_csv(f"Plots/{dataset}/test_{test_dataset}/RF_train_test_sep/union_cluster_genes/{dataset}_RF_20runs_random_features_100pct_union_cluster_genes_extended_results.csv")
    if include_fs:
        fs_100pct = pd.read_csv(f"Plots/{dataset}/test_{test_dataset}/RF_train_test_sep/fs_list/{dataset}_RF_20runs_random_features_100pct_fs_list_extended_results.csv")

else:
    # try:
    # except FileNotFoundError as e:
        hvg_100pct = pd.read_csv(f"Plots/{dataset}/{model}/hvgs/{dataset}_{model}_20runs_random_features_100pct_hvgs_extended_results.csv")
        nonhvg_100pct = pd.read_csv(f"Plots/{dataset}/{model}/non_hvgs/{dataset}_{model}_20runs_random_features_100pct_non_hvgs_extended_results.csv")
        hk_100pct = pd.read_csv(f"Plots/{dataset}/{model}/hk_genes/{dataset}_{model}_20runs_random_features_100pct_hk_genes_extended_results.csv")
        uc_100pct = pd.read_csv(f"Plots/{dataset}/{model}/union_cluster_genes/{dataset}_{model}_20runs_random_features_100pct_union_cluster_genes_extended_results.csv")
        if include_fs:
            fs_100pct = pd.read_csv(f"Plots/{dataset}/{model}/fs_list/{dataset}_{model}_20runs_random_features_100pct_fs_list_extended_results.csv")
    

hvg_100pct.columns, nonhvg_100pct.columns, hk_100pct.columns, uc_100pct.columns, fs_100pct.columns if include_fs else "FS results not included"

metric = 'PR AUC'  # Change to 'Accuracy', 'PR AUC', or 'AUC (ROC AUC OVR)' as needed
if _metric_override:
    metric = _metric_override
cols_to_select = [
    f'{metric} Mean', 
    # f'{metric} Median', 
    f'{metric} STD'
     ]


mean_100pct_hvg = hvg_100pct.mean()
std_100pct_hvg  = hvg_100pct.std(ddof=1)

mean_100pct_hvg_auprc =  mean_100pct_hvg[metric]
std_100pct_hvg_auprc = std_100pct_hvg[metric]

mean_100pct_nonhvg = nonhvg_100pct.mean()
std_100pct_nonhvg  = nonhvg_100pct.std(ddof=1)

mean_100pct_nonhvg_auprc =  mean_100pct_nonhvg[metric]
std_100pct_nonhvg_auprc = std_100pct_nonhvg[metric]

mean_100pct_hk = hk_100pct.mean()
std_100pct_hk  = hk_100pct.std(ddof=1)

mean_100pct_hk_auprc =  mean_100pct_hk[metric]
std_100pct_hk_auprc = std_100pct_hk[metric]

mean_100pct_uc = uc_100pct.mean()
std_100pct_uc  = uc_100pct.std(ddof=1)

mean_100pct_uc_auprc =  mean_100pct_uc[metric]
std_100pct_uc_auprc = std_100pct_uc[metric]  

if include_fs:
    mean_100pct_fs = fs_100pct.mean()
    std_100pct_fs  = fs_100pct.std(ddof=1)

    mean_100pct_fs_auprc =  mean_100pct_fs[metric]
    std_100pct_fs_auprc = std_100pct_fs[metric]


print(f"mean_100pct_hvg_auprc: {mean_100pct_hvg_auprc}, std_100pct_hvg_auprc: {std_100pct_hvg_auprc}")
print(f"mean_100pct_nonhvg_auprc: {mean_100pct_nonhvg_auprc}, std_100pct_nonhvg_auprc: {std_100pct_nonhvg_auprc}")
print(f"mean_100pct_hk_auprc: {mean_100pct_hk_auprc}, std_100pct_hk_auprc: {std_100pct_hk_auprc}")
print(f"mean_100pct_uc_auprc: {mean_100pct_uc_auprc}, std_100pct_uc_auprc: {std_100pct_uc_auprc}")
if include_fs: 
    print(f"mean_100pct_fs_auprc: {mean_100pct_fs_auprc}, std_100pct_fs_auprc: {std_100pct_fs_auprc}")



if train_test_sep:
    print("Using separate train-test split for evaluation.")
    hvg_results = pd.read_csv(f"Plots/{dataset}/test_{test_dataset}/RF_train_test_sep/hvgs/{dataset}_RF_(D)_random_features_hvgs_extended_results.csv")
    non_hvg_results = pd.read_csv(f"Plots/{dataset}/test_{test_dataset}/RF_train_test_sep/non_hvgs/{dataset}_RF_(D)_random_features_non_hvgs_extended_results.csv")
    hk_results = pd.read_csv(f"Plots/{dataset}/test_{test_dataset}/RF_train_test_sep/hk_genes/{dataset}_RF_(D)_random_features_hk_genes_extended_results.csv")
    union_cluster_genes_results = pd.read_csv(f"Plots/{dataset}/test_{test_dataset}/RF_train_test_sep/union_cluster_genes/{dataset}_RF_(D)_random_features_union_cluster_genes_extended_results.csv")
    if include_fs:
        fs_results = pd.read_csv(f"Plots/{dataset}/test_{test_dataset}/RF_train_test_sep/fs_list/{dataset}_RF_(D)_random_features_fs_list_extended_results.csv")
else:

    hk_results = pd.read_csv(f"Plots/{dataset}/{model}/hk_genes/{dataset}_{model}_(D)_random_features_hk_genes_extended_results.csv")
    hvg_results = pd.read_csv(f"Plots/{dataset}/{model}/hvgs/{dataset}_{model}_(D)_random_features_hvgs_extended_results.csv")
    non_hvg_results = pd.read_csv(f"Plots/{dataset}/{model}/non_hvgs/{dataset}_{model}_(D)_random_features_non_hvgs_extended_results.csv")
    union_cluster_genes_results = pd.read_csv(f"Plots/{dataset}/{model}/union_cluster_genes/{dataset}_{model}_(D)_random_features_union_cluster_genes_extended_results.csv")
    if include_fs:
        fs_results = pd.read_csv(f"Plots/{dataset}/{model}/fs_list/{dataset}_{model}_(D)_random_features_fs_list_extended_results.csv")


if include_fs:
    fs_list_pr_auc = fs_results[cols_to_select].copy()
    fs_list_pr_auc.rename(columns={
        f'{metric} Mean': f'FS {metric} Mean',
        # f'{metric} Median': f'FS {metric} Median',
        f'{metric} STD': f'FS {metric} STD'
    }, inplace=True)

cluster_genes_pr_auc = union_cluster_genes_results[cols_to_select].copy()
cluster_genes_pr_auc.rename(columns={
    f'{metric} Mean': f'Cluster Genes {metric} Mean',
    # f'{metric} Median': f'Cluster Genes {metric} Median',
    f'{metric} STD': f'Cluster Genes {metric} STD'
}, inplace=True)

hk_pr_auc = hk_results[cols_to_select].copy()
hk_pr_auc.rename(columns={
    f'{metric} Mean': f'HK {metric} Mean',
    # f'{metric} Median': f'HK {metric} Median',
    f'{metric} STD': f'HK {metric} STD'
}, inplace=True)

non_hvg_pr_auc = non_hvg_results[cols_to_select].copy()
non_hvg_pr_auc.rename(columns={
    f'{metric} Mean': f'Non-HVG {metric} Mean',
    # f'{metric} Median': f'Non-HVG {metric} Median',
    f'{metric} STD': f'Non-HVG {metric} STD'
}, inplace=True)


hvg_pr_auc = hvg_results[cols_to_select].copy()
hvg_pr_auc.rename(columns={
    f'{metric} Mean': f'HVG {metric} Mean',
    # f'{metric} Median': f'HVG {metric} Median',
    f'{metric} STD': f'HVG {metric} STD'
}, inplace=True)


if include_fs:
    dfs = [fs_list_pr_auc, hvg_pr_auc, non_hvg_pr_auc, hk_pr_auc, cluster_genes_pr_auc]
else:
    dfs = [hvg_pr_auc, non_hvg_pr_auc, hk_pr_auc, cluster_genes_pr_auc]
final_pr_auc = dfs[0]
for df in dfs[1:]:
    final_pr_auc = final_pr_auc.join(df, how='inner')


if include_fs:
    print(f"Final {metric} DataFrame with FS included:")
    final_pr_auc[[f'FS {metric} Mean', f'HVG {metric} Mean', f'Non-HVG {metric} Mean', f'HK {metric} Mean', f'Cluster Genes {metric} Mean']]
else:
    print(f"Final {metric} DataFrame without FS:")
    final_pr_auc[[f'HVG {metric} Mean', f'Non-HVG {metric} Mean', f'HK {metric} Mean', f'Cluster Genes {metric} Mean']]


import matplotlib.pyplot as plt

x1 = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])  # % values corresponding to rows
x2 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])  # % values corresponding to rows

hue_order=['FS', 'HVG', 'Non-HVG', 'HK', 'UC']
palette={'FS': "#000000", 'HVG': "#0173B2" , 'Non-HVG': '#029E73', 'HK': '#D55E00', 'UC': '#CC78BC'},



if include_fs:
    fs_mean = final_pr_auc[f"FS {metric} Mean"].values
    fs_std  = final_pr_auc[f"FS {metric} STD"].values

hvg_mean = final_pr_auc[f"HVG {metric} Mean"].values
hvg_std  = final_pr_auc[f"HVG {metric} STD"].values

nonhvg_mean = final_pr_auc[f"Non-HVG {metric} Mean"].values
nonhvg_std  = final_pr_auc[f"Non-HVG {metric} STD"].values

hk_mean = final_pr_auc[f"HK {metric} Mean"].values
hk_std  = final_pr_auc[f"HK {metric} STD"].values

cluster_genes_mean = final_pr_auc[f"Cluster Genes {metric} Mean"].values
cluster_genes_std  = final_pr_auc[f"Cluster Genes {metric} STD"].values



fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

# left: 0.1–0.9%
axes[0].errorbar(x1, hvg_mean[0:9], yerr=hvg_std[0:9], marker="o", capsize=4, label="HVG", color=palette[0]['HVG'])
axes[0].errorbar(x1, nonhvg_mean[0:9], yerr=nonhvg_std[0:9], marker="s", capsize=4, label="Non-HVG", color=palette[0]['Non-HVG'])
axes[0].errorbar(x1, hk_mean[0:9], yerr=hk_std[0:9], marker="^", capsize=4, label="HK", alpha=0.7, color=palette[0]['HK'])
axes[0].errorbar(x1, cluster_genes_mean[0:9], yerr=cluster_genes_std[0:9], marker="d", capsize=4, label="Cluster Genes", color=palette[0]['UC'])
if include_fs:
    axes[0].errorbar(x1, fs_mean[0:9], yerr=fs_std[0:9], marker="x", capsize=4, label="FS List", color=palette[0]['FS'])

axes[0].set_title("range 0.1% – 0.9%, step 0.1%")

axes[0].set_ylabel(f"{metric} (Mean ± SD) 20 runs")
axes[0].spines["right"].set_visible(False)
axes[0].spines["top"].set_visible(False)
# axes[0].right(alpha=0.3)
axes[0].grid(alpha=0.3)
axes[0].set_xticks(x1)
axes[0].minorticks_on()


axes[1].errorbar(x2, hvg_mean[9:19], yerr=hvg_std[9:19], marker="o", capsize=4, label="HVG", color=palette[0]['HVG'])
axes[1].errorbar(x2, nonhvg_mean[9:19], yerr=nonhvg_std[9:19], marker="s", capsize=4, label="Non-HVG", color=palette[0]['Non-HVG'])
axes[1].errorbar(x2, hk_mean[9:19], yerr=hk_std[9:19], marker="^", capsize=4, label="HK", alpha=0.7, color=palette[0]['HK'])
axes[1].errorbar(x2, cluster_genes_mean[9:19], yerr=cluster_genes_std[9:19], marker="d", capsize=4, label="Cluster Genes", color=palette[0]['UC'])
if include_fs:
    axes[1].errorbar(x2, fs_mean[9:19], yerr=fs_std[9:19], marker="x", capsize=4, label="FS List", color=palette[0]['FS'])

axes[1].set_title("range 1.0% – 10.0%, step 1.0%")
# axes[1].set_xlabel("% features")
axes[1].spines["left"].set_visible(False)
axes[1].spines["top"].set_visible(False)
axes[1].grid(alpha=0.3)
axes[1].set_xticks(x2)
axes[1].minorticks_on()

baselines = {
    "HVG": (mean_100pct_hvg_auprc, std_100pct_hvg_auprc),
    "Non-HVG": (mean_100pct_nonhvg_auprc, std_100pct_nonhvg_auprc),
    "HK": (mean_100pct_hk_auprc, std_100pct_hk_auprc),
    "UC": (mean_100pct_uc_auprc, std_100pct_uc_auprc),
    # "FS": (mean_100pct_fs_auprc, std_100pct_fs_auprc),
}

if include_fs:
    baselines["FS"] = (mean_100pct_fs_auprc, std_100pct_fs_auprc)

for name, (mean, _) in baselines.items():
    for ax in axes:
        ax.axhline(
            mean,
            linestyle="--",
            linewidth=2,
            alpha=0.8,
            color=palette[0][name],
            label=f"100% {name}s ({num_hvgs if name == 'HVG' else num_nonhvgs if name == 'Non-HVG' else num_hk if name == 'HK' else num_ucs if name == 'UC' else num_fs if name == 'FS' else ""}) ({baselines[name][0]:.3f} ± {baselines[name][1]:.3f})"
        )


handles, labels = [], []

for ax in axes:
    h, l = ax.get_legend_handles_labels()
    handles.extend(h)
    labels.extend(l)

# remove duplicates (important)
by_label = dict(zip(labels, handles))

fig.legend(
    by_label.values(),
    by_label.keys(),
    loc="lower center",
    ncol=2,              # adjust
    frameon=False,
    fontsize=10
)

fig.subplots_adjust(bottom=0.30)

ax.set_ylim(0.0, 1.0)
# axes[0].legend(by_label.values(), by_label.keys(), frameon=False)
plt.xlabel("% features")
if train_test_sep:
    plt.suptitle(f"Train: {dataset} (samples: {num_samples}), Test: {test_dataset} (samples: {test_num_samples}), classes: {num_classes} \n {model} {metric} vs Percentage of Randomly Selected Features", y=1.02)
    plt.savefig(f"Plots/{dataset}/test_{test_dataset}/RF_train_test_sep/train_{dataset}_test_{test_dataset}_merged_line_plot_{metric}.pdf", bbox_inches='tight', dpi=600)
else:
    plt.suptitle(f"{dataset} (samples:{num_samples}, classes:{num_classes}) \n {model} {metric} vs Percentage of Randomly Selected Features", y=1.02)
    plt.savefig(f"Plots/{dataset}/{model}/{dataset}_merged_line_plot_{metric}.pdf", bbox_inches='tight', dpi=600)

