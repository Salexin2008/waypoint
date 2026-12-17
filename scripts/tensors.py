import torch

shape_1 = (3,4)
shape_2 = (4,2)

def find_device():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        print("using cpu")
        device = torch.device("cpu")
    return device

def main():
    device = find_device()
    x = torch.rand(shape_1, device=device)
    y = torch.rand(shape_2, device=device)
    print(x @ y)

main()