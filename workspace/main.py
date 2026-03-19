import torch
import torch.nn as nn

def ein_dot(a, b):
    return torch.einsum("ij, jk -> ik", a, b)

def ein_transpose(A):
    return torch.einsum("ij->ji", A)

def ein_mat_to_vec(A):
    return torch.einsum("ij->i", A)

def ein_batch_mat_mul(a,b):
    return torch.einsum("bik,bkj -> bij", a, b)

def ein_linear(A, B):
    return torch.einsum("hi, i -> h", A, B)

if __name__ == "__main__":
    A = torch.randn(2, 2, 3)
    B = torch.randn(2, 3, 4)

    H = torch.randn(2, 3)
    I = torch.randn(3)
    # print("Matrix A:\n", A, "\n")
    # print("Matrix A Transpose:\n", ein_transpose(A), "\n")

    print("Matrix A:\n", A, "\n")
    print("Matrix B:\n", B, "\n")

    # print("Matrix A Dot B:\n", ein_dot(A, B), "\n")

    # print("Matrix A to Vector:\n", ein_mat_to_vec(A), "\n")

    print("Batch Matrix Multiplication: \n", ein_batch_mat_mul(A, B), "\n")

    print("Linear: \n", ein_linear(H, I), "\n")
