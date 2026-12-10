import torch

def find_device() -> torch.device:
    mps_available = torch.backends.mps.is_available()
    if mps_available:
        print("mps available")
        device = torch.device("mps")
    else:
        print("mps not available, using cpu")
        device = torch.device("cpu")
    return device


def main():
    print(torch.__version__)
    device = find_device()
    x = torch.tensor([1., 2.], device=device)
    y = torch.tensor([2., 3.], device=torch.device("cpu"))
    print(x+y.to(device))

if __name__ == "__main__":
    main()