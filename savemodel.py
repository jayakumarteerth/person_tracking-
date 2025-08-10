import torchreid
import os
import torch

def save_osnet_model():
    # Create models directory if it doesn't exist
    os.makedirs("models", exist_ok=True)
    
    # Initialize the model
    model = torchreid.models.build_model(
        "osnet_ain_x1_0",
        num_classes=1,  # Dummy class count
        pretrained=True
    )
    
    # Save the model weights using torch.save
    model_save_path = "models/osnet_ain_x1_0_imagenet.pth"
    torch.save(model.state_dict(), model_save_path)
    print("OSNet model saved successfully!")

if __name__ == "__main__":
    save_osnet_model()
