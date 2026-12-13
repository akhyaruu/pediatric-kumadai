"""
Evaluation metrics. [kumadai] Only AUROC/AUPR of the diagnosis and AUROC of each concept (averaged over the concepts
in train_mvcbm.py) are computed; the other metrics of the original code were removed.
"""
import inspect
import os
from pathlib import Path
from shutil import rmtree

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, auc, precision_recall_curve, roc_auc_score

matplotlib.use("Agg")


def _curve_style(display_cls, alpha=0.3, lw=1):
    """
    [kumadai] Line style for RocCurveDisplay / PrecisionRecallDisplay.from_predictions. Newer scikit-learn versions
    take it as curve_kwargs (passing alpha/lw directly fails, e.g. on Kaggle); older versions take keyword arguments.
    """
    style = {"alpha": alpha, "lw": lw}
    if "curve_kwargs" in inspect.signature(display_cls.from_predictions).parameters:
        return {"curve_kwargs": style}
    return style


class ROC:
    """
    A class for visualising ROC curves over several data folds
    """

    def __init__(self, folds, epochs):
        # Store all information and figures in dictionaries
        self.folds = folds
        self.mean_fpr = np.linspace(0, 1, 100)
        self.tprs = {}
        self.aucs = {}
        self.axes = {}
        self.figs = {}

        for epoch in epochs:
            fig, ax = plt.subplots()
            self.figs[epoch] = fig
            self.axes[epoch] = ax
            self.tprs[epoch] = []
            self.aucs[epoch] = []

    def update(self, epoch, fold, y_true, y_pred):
        """
        Compute ROC and AUROC and store the results globally
        """
        viz = RocCurveDisplay.from_predictions(
            y_true,
            y_pred,
            name=f"ROC fold {fold}",
            ax=self.axes[epoch],
            **_curve_style(RocCurveDisplay),
        )
        interp_tpr = np.interp(self.mean_fpr, viz.fpr, viz.tpr)
        interp_tpr[0] = 0.0
        self.tprs[epoch].append(interp_tpr)
        self.aucs[epoch].append(viz.roc_auc)

    def save(self, roc_dir):
        """
        Generate ROC figures and save them
        """
        print("Writing ROC curve files")
        if roc_dir.exists() and roc_dir.is_dir():
            rmtree(roc_dir)
        try:
            os.mkdir(roc_dir)
        except OSError:
            print("Could not create ROC directory...")
            quit()

        f = open(Path(roc_dir, "summary.csv"), "w")
        f.write("Epoch,AUROC, std\n")

        for epoch in self.tprs.keys():
            # Plot mean true positive rate and area under curve
            mean_tpr = np.mean(self.tprs[epoch], axis=0)
            mean_tpr[-1] = 1.0
            mean_auc = auc(self.mean_fpr, mean_tpr)
            std_auc = np.std(self.aucs[epoch])
            self.axes[epoch].plot(
                self.mean_fpr,
                mean_tpr,
                color="b",
                label=r"Mean ROC (AUC = %0.2f $\pm$ %0.2f)" % (mean_auc, std_auc),
                lw=2,
                alpha=0.8,
            )
            f.write("{},{},{}\n".format(epoch, mean_auc, std_auc))

            # Plot standard deviation
            std_tpr = np.std(self.tprs[epoch], axis=0)
            tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
            tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
            self.axes[epoch].fill_between(
                self.mean_fpr,
                tprs_lower,
                tprs_upper,
                color="grey",
                alpha=0.2,
                label=r"$\pm$ 1 std. dev.",
            )

            # Plot diagonal
            self.axes[epoch].plot([0, 1], [0, 1], linestyle="--", lw=2, color="r", alpha=0.8)

            self.axes[epoch].set(
                xlim=[-0.05, 1.05],
                ylim=[-0.05, 1.05],
                title=f"ROC {self.folds}-fold for epoch {epoch}",
            )

            # Plot legend
            self.axes[epoch].legend(loc="lower right")
            self.figs[epoch].savefig(os.path.join(roc_dir, f"ROC_epoch{epoch}.png"))


class PRC:
    """
    A class for visualising precision-recall curves (PRC) over several data folds
    """

    def __init__(self, folds, epochs):
        # Store all information and figures in dictionaries
        self.folds = folds
        self.mean_recall = np.linspace(0, 1, 100)
        self.prec = {}
        self.auc = {}
        self.axes = {}
        self.figs = {}

        for epoch in epochs:
            fig, ax = plt.subplots()
            self.figs[epoch] = fig
            self.axes[epoch] = ax
            self.prec[epoch] = []
            self.auc[epoch] = []

    def update(self, epoch, fold, y_true, y_pred):
        """
        Compute PRC and AUPRC and store the results globally
        """
        viz = PrecisionRecallDisplay.from_predictions(
            y_true,
            y_pred,
            name=f"PR fold {fold}",
            ax=self.axes[epoch],
            **_curve_style(PrecisionRecallDisplay),
        )
        interp_prec = np.interp(self.mean_recall, viz.recall[::-1], viz.precision[::-1])
        interp_prec[0] = 1.0
        self.prec[epoch].append(interp_prec)
        self.auc[epoch].append(auc(viz.recall, viz.precision))

    def save(self, prc_dir):
        """
        Generate PRC figures and save them
        """
        print("Writing PRC curve files")
        if prc_dir.exists() and prc_dir.is_dir():
            rmtree(prc_dir)
        try:
            os.mkdir(prc_dir)
        except OSError:
            print("Could not create PRC directory...")
            quit()

        f = open(Path(prc_dir, "summary.csv"), "w")
        f.write("Epoch,AUPR, std\n")

        for epoch in self.prec.keys():
            # Plot mean true positive rate and area under curve
            mean_prec = np.mean(self.prec[epoch], axis=0)
            mean_avg_p = np.mean(self.auc[epoch])
            std_auc = np.std(self.auc[epoch])
            self.axes[epoch].plot(
                self.mean_recall,
                mean_prec,
                color="b",
                label=r"Mean PRC (AUPR = %0.2f $\pm$ %0.2f)" % (mean_avg_p, std_auc),
                lw=2,
                alpha=0.8,
            )

            f.write("{},{},{}\n".format(epoch, mean_avg_p, std_auc))

            # Plot standard deviation
            std_tpr = np.std(self.prec[epoch], axis=0)
            tprs_upper = np.minimum(mean_prec + std_tpr, 1)
            tprs_lower = np.maximum(mean_prec - std_tpr, 0)
            self.axes[epoch].fill_between(
                self.mean_recall,
                tprs_lower,
                tprs_upper,
                color="grey",
                alpha=0.2,
                label=r"$\pm$ 1 std. dev.",
            )

            # Plot the diagonal
            f_scores = np.linspace(0.2, 0.8, num=4)
            for f_score in f_scores:
                x = np.linspace(0.01, 1)
                y = f_score * x / (2 * x - f_score)
                (l,) = self.axes[epoch].plot(x[y >= 0], y[y >= 0], color="gray", alpha=0.2)
                self.axes[epoch].annotate("f1={0:0.1f}".format(f_score), xy=(0.9, y[45] + 0.02))

            self.axes[epoch].set(
                xlim=[-0.05, 1.05],
                ylim=[-0.05, 1.05],
                title=f"PRC {self.folds}-fold for epoch {epoch}",
            )

            # Plot legend
            self.axes[epoch].legend(loc="lower left")
            self.figs[epoch].savefig(os.path.join(prc_dir, f"PRC_epoch{epoch}.png"))

        f.close()


def calc_tMetrics(y_true, y_score):
    """
    AUROC and AUPR of the (binary) diagnosis
    """
    y_true = y_true.cpu().numpy()
    y_score = y_score.detach().cpu().numpy()
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    return {"auroc": roc_auc_score(y_true, y_score), "aupr": auc(recall, precision)}


def calc_concept_auroc(y_true, y_score):
    """
    AUROC of a single binary concept; NaN when the set contains only one class (AUROC is undefined then)
    """
    y_true = y_true.cpu().numpy()
    y_score = y_score.detach().cpu().numpy()
    if len(np.unique(y_true)) != 2:
        return np.nan
    return roc_auc_score(y_true, y_score)
