import torch

def find_device():
    mps_available = torch.backends.mps.is_available()
    if mps_available:
        print("mps available")
        device = torch.device("mps")
        return device
    else:
        print("mps not available, using cpu")
        device = torch.device("cpu")
        return device
def main():
    print(torch.__version__)
    device = find_device()
    
    

# this calls main
main()