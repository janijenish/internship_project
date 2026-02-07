# =====================================
# Matrix Operations Tool using NumPy
# =====================================

import numpy as np


def input_matrix(rows, cols, name="Matrix"):
    print(f"\nEnter elements for {name}:")
    matrix = []
    for i in range(rows):
        row = list(map(float, input(f"Row {i+1}: ").split()))
        matrix.append(row)
    return np.array(matrix)


def display_matrix(matrix, name="Result"):
    print(f"\n{name}:")
    print(matrix)


def matrix_addition():
    r, c = map(int, input("Enter rows and columns: ").split())
    A = input_matrix(r, c, "Matrix A")
    B = input_matrix(r, c, "Matrix B")
    display_matrix(A + B, "A + B")


def matrix_subtraction():
    r, c = map(int, input("Enter rows and columns: ").split())
    A = input_matrix(r, c, "Matrix A")
    B = input_matrix(r, c, "Matrix B")
    display_matrix(A - B, "A - B")


def matrix_multiplication():
    r1, c1 = map(int, input("Enter rows and columns for Matrix A: ").split())
    A = input_matrix(r1, c1, "Matrix A")

    r2, c2 = map(int, input("Enter rows and columns for Matrix B: ").split())
    B = input_matrix(r2, c2, "Matrix B")

    if c1 != r2:
        print("\n❌ Matrix multiplication not possible (columns of A must equal rows of B).")
        return

    display_matrix(np.dot(A, B), "A × B")


def matrix_transpose():
    r, c = map(int, input("Enter rows and columns: ").split())
    A = input_matrix(r, c, "Matrix")
    display_matrix(A.T, "Transpose")


def matrix_determinant():
    n = int(input("Enter order of square matrix: "))
    A = input_matrix(n, n, "Matrix")
    det = np.linalg.det(A)
    print(f"\nDeterminant: {det:.4f}")


def main():
    while True:
        print("\n===== MATRIX OPERATIONS TOOL =====")
        print("1. Matrix Addition")
        print("2. Matrix Subtraction")
        print("3. Matrix Multiplication")
        print("4. Matrix Transpose")
        print("5. Matrix Determinant")
        print("6. Exit")

        choice = input("Enter your choice (1-6): ")

        if choice == "1":
            matrix_addition()
        elif choice == "2":
            matrix_subtraction()
        elif choice == "3":
            matrix_multiplication()
        elif choice == "4":
            matrix_transpose()
        elif choice == "5":
            matrix_determinant()
        elif choice == "6":
            print("\nExiting Matrix Operations Tool. Goodbye!")
            break
        else:
            print("\n❌ Invalid choice. Try again.")


if __name__ == "__main__":
    main()
