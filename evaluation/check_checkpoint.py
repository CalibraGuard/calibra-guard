import torch

checkpoint_path = "checkpoints/best_resnet18.pth"

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False
)

print("Checkpoint verification")
print("-----------------------")
print("Best epoch:", checkpoint["epoch"])
print("Best validation accuracy:", checkpoint["best_accuracy"])
print("Number of classes:", len(checkpoint["classes"]))
print("Classes:", checkpoint["classes"])
print("Model weights:", len(checkpoint["model_state_dict"]))