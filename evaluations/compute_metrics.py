import torch
from fvcore.nn import FlopCountAnalysis


def evaluate_early_exits(model, dataloader, device="cuda"):
    model.eval()
    model.to(device)

    # ---------------------------------------------------------
    # 1. ESTABLISH COMPUTE COSTS USING FVCORE
    # ---------------------------------------------------------
    # Create a dummy image matching CIFAR dimensions
    dummy_input = torch.randn(1, 3, 32, 32).to(device)

    # Compute FLOPs. Ensure the target sub-modules are evaluated properly
    flops_exit_1 = FlopCountAnalysis(model.exit_1_path, dummy_input).total()
    flops_exit_2 = FlopCountAnalysis(model.exit_2_path, dummy_input).total()
    C_FULL = FlopCountAnalysis(model, dummy_input).total()

    # Map exit indices to predetermined FLOP costs
    exit_costs = {1: flops_exit_1, 2: flops_exit_2, 3: C_FULL}

    # ---------------------------------------------------------
    # 2. INITIALIZE TRACKERS
    # ---------------------------------------------------------
    total_compute = 0.0
    correct_ee = 0
    correct_full = 0
    total_images = 0

    underthinking_count = 0
    overthinking_count = 0

    # ---------------------------------------------------------
    # 3. EVALUATION LOOP
    # ---------------------------------------------------------
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            # Expected outputs:
            # - ee_logits: dict mapping exit_idx -> tensor of shape (B, num_classes)
            #              or tensor of shape (num_exits, B, num_classes)
            # - final_logits: tensor of shape (B, num_classes)
            # - chosen_exit_idx: 1D tensor of shape (B,) containing exit indices (1, 2, or 3)
            ee_logits, final_logits, chosen_exit_idx = model(images)

            # Convert raw logits to class predictions (B,)
            ee_preds = {}
            for exit_idx, logits in ee_logits.items():
                ee_preds[exit_idx] = (
                    torch.argmax(logits, dim=-1)
                    if logits.ndim > 1
                    else logits.long()
                )

            final_preds = (
                torch.argmax(final_logits, dim=-1)
                if final_logits.ndim > 1
                else final_logits.long()
            )
            chosen_exit_idx = chosen_exit_idx.squeeze().long()

            batch_size = labels.size(0)

            # Process samples in the batch
            for i in range(batch_size):
                target = labels[i].item()
                chosen_exit = chosen_exit_idx[i].item()

                pred_ee = ee_preds[chosen_exit][i].item()
                pred_final = final_preds[i].item()

                # 1. Track FLOP cost
                total_compute += exit_costs[chosen_exit]

                # 2. Track Accuracies
                if pred_ee == target:
                    correct_ee += 1
                if pred_final == target:
                    correct_full += 1

                # 3. Underthinking:
                # Exited prematurely (< 3) and got it wrong, but the full-depth model got it right
                if chosen_exit < 3 and pred_ee != target and pred_final == target:
                    underthinking_count += 1

                # 4. Overthinking:
                # Waited past an exit where it was already correct, but failed later.
                # (e.g., reached exit 2 or 3, was wrong at chosen exit, but an earlier exit was right)
                if pred_ee != target:
                    for earlier_exit in range(1, chosen_exit):
                        if ee_preds[earlier_exit][i].item() == target:
                            overthinking_count += 1
                            break

                total_images += 1

    # ---------------------------------------------------------
    # 4. CALCULATE AGGREGATES
    # ---------------------------------------------------------
    if total_images == 0:
        raise ValueError("The dataloader is empty.")

    # Average Compute: C_EE = (1 / N) * sum(C(e_j))
    C_EE = total_compute / total_images

    # Compute Savings: CS = 1 - (C_EE / C_FULL)
    CS = 1.0 - (C_EE / C_FULL)

    # Accuracy: A = correct / total
    A_EE = correct_ee / total_images
    A_Full = correct_full / total_images
    accuracy_delta = A_EE - A_Full

    # ---------------------------------------------------------
    # 5. OUTPUT RESULTS
    # ---------------------------------------------------------
    print("--- Evaluation Results ---")
    print(f"Average Early Exit Compute (C_EE): {C_EE:,.0f} FLOPs")
    print(f"Compute Savings (CS):             {CS * 100:.2f}%")
    print(f"Full Depth Accuracy (A_Full):     {A_Full * 100:.2f}%")
    print(f"Early Exit Accuracy (A_EE):       {A_EE * 100:.2f}%")
    print(f"Accuracy Delta (ΔA):              {accuracy_delta * 100:.2f}%")
    print(f"Underthinking Count:              {underthinking_count} images")
    print(f"Overthinking Count:               {overthinking_count} images")

    return C_EE, CS, accuracy_delta
