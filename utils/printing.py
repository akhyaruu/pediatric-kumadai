"""
Utility functions for printing the output
"""
import numpy as np


def print_epoch_val_scores(config, mode, target_loss, concepts_loss, summed_concepts_loss, total_loss, t_metrics,
						   c_aurocs, print_all_c=True):
	print(f"(Mode = {mode}) Epoch validation scores:")

	print(f"        Concepts summed loss: {summed_concepts_loss}")
	if print_all_c:
		for concept_idx in range(len(concepts_loss)):
			print(f"            Concept {concept_idx} loss: {concepts_loss[concept_idx]} AUROC: {c_aurocs[concept_idx]}")
	print(f"        Concepts mean AUROC: {np.nanmean(c_aurocs)}")

	print("        Target")
	print(f"            Target loss: {target_loss}")
	print(f"            AUROC: {t_metrics['auroc']} AUPR: {t_metrics['aupr']}")

	print(f"        Total loss: {total_loss}")


def print_epoch_val_scores_(config, mode, val_loss, val_s_concepts_loss, t_metrics, c_aurocs, print_all_c=True):
	print(f"(Mode = {mode}) Epoch validation scores:")

	if mode == "sc":
		print(f"        Concepts summed loss: {val_loss}")
		if print_all_c:
			for concept_idx in range(len(val_s_concepts_loss)):
				print(f"            Concept {concept_idx} loss: {val_s_concepts_loss[concept_idx]} AUROC: {c_aurocs[concept_idx]}")
		print(f"        Concepts mean AUROC: {np.nanmean(c_aurocs)}")

	elif mode == "t":
		print("        Target")
		print(f"            Target loss: {val_loss}")
		print(f"            AUROC: {t_metrics['auroc']} AUPR: {t_metrics['aupr']}")
