# ============================================
# Taller Inteligencia Computacional - Punto 2a y 2b
# LMS (Least Mean Squares) - Hosman J. Nieto C.
# ============================================

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.model_selection import train_test_split

# ============================================
# 1️⃣ CARGA Y PREPARACIÓN DE DATOS
# ============================================
data = loadmat("set2.mat")
clase1 = data['clase1']
clase2 = data['clase2']

# Construcción del dataset
X = np.vstack((clase1, clase2))
y = np.hstack((
    np.ones(clase1.shape[0]),    # Clase +1
    -np.ones(clase2.shape[0])    # Clase -1
))

# Agregar columna de bias
X_aug = np.hstack((np.ones((X.shape[0], 1)), X))

# Separar 70% entrenamiento y 30% validación
X_train, X_val, y_train, y_val = train_test_split(
    X_aug, y, test_size=0.3, random_state=42, stratify=y
)

# ============================================
# 2️⃣ FUNCIÓN LMS CON VALIDACIÓN Y PARO INTELIGENTE
# ============================================
def lms_train(X_train, y_train, X_val, y_val,
              eta=0.05, max_epochs=500, tol_error=1e-4, tol_grad=1e-5):
    """
    Entrena una neurona LMS (Least Mean Squares)
    con condiciones de terminación:
     - error cuadrático medio (MSE)
     - gradiente mínimo (Δw)
     - número máximo de épocas

    También calcula y guarda el MSE de entrenamiento y validación
    para analizar la capacidad de generalización.
    """

    n_samples, n_features = X_train.shape
    w = np.random.uniform(-1, 1, n_features)# Pesos iniciales pequeños

    mse_train_hist = []
    mse_val_hist = []

    for epoch in range(max_epochs):
        w_prev = w.copy()
        indices = np.random.permutation(n_samples)

        # Entrenamiento online (se actualiza por cada muestra)
        for i in indices:
            xi = X_train[i]
            yi = y_train[i]
            y_pred = np.dot(w, xi)
            e = yi - y_pred
            w = w + eta * e * xi

        # Calcular MSE de entrenamiento y validación
        mse_train = np.mean((y_train - X_train.dot(w))**2)
        mse_val = np.mean((y_val - X_val.dot(w))**2)
        mse_train_hist.append(mse_train)
        mse_val_hist.append(mse_val)

        # Criterios de parada
        grad_norm = np.linalg.norm(w - w_prev)
        if mse_train < tol_error:
            print(f"✅ Paro por error (MSE_train={mse_train:.6f}) en época {epoch+1}")
            break
        if grad_norm < tol_grad:
            print(f"✅ Paro por gradiente (Δw={grad_norm:.2e}) en época {epoch+1}")
            break
        if epoch + 1 == max_epochs:
            print("⚠️ Se alcanzó el número máximo de épocas")

    return w, mse_train_hist, mse_val_hist

# ============================================
# 3️⃣ ENTRENAMIENTO DEL LMS
# ============================================
eta = 0.05
w, mse_train_hist, mse_val_hist = lms_train(X_train, y_train, X_val, y_val,
                                            eta=eta, max_epochs=500,
                                            tol_error=1e-4, tol_grad=1e-5)

# ============================================
# 4️⃣ RESULTADOS NUMÉRICOS
# ============================================
print("\n🧮 Pesos finales del modelo LMS:")
print(f"w0 (bias) = {w[0]:+.6f}")
print(f"w1 = {w[1]:+.6f}")
print(f"w2 = {w[2]:+.6f}")

print("\n📘 Ecuación discriminante del clasificador:")
print(f"f(x1,x2) = {w[0]:+.4f} + {w[1]:+.4f}*x1 + {w[2]:+.4f}*x2 = 0")

# ============================================
# 5️⃣ ERROR DE GENERALIZACIÓN
# ============================================
y_pred_val = np.dot(X_val, w)
y_pred_class = np.sign(y_pred_val)

# Error de clasificación (%)
error_clasif = np.mean(y_pred_class != y_val)
# MSE en validación
mse_val = np.mean((y_val - y_pred_val)**2)

print(f"\n📊 Error de clasificación (generalización): {error_clasif*100:.2f}%")
print(f"📉 Error cuadrático medio en validación (MSE_val): {mse_val:.6f}")

# ============================================
# 6️⃣ GRAFICAR ERRORES (TRAIN VS VALIDACIÓN)
# ============================================
plt.figure(figsize=(7,4))
plt.plot(mse_train_hist, label='Entrenamiento (MSE)', color='blue')
plt.plot(mse_val_hist, label='Generalización (MSE Validación)', color='red', linestyle='--')
plt.xlabel('Épocas')
plt.ylabel('Error cuadrático medio')
plt.title('Evolución del error de entrenamiento y generalización (LMS)')
plt.legend()
plt.grid(True)
plt.show()

# ============================================
# 7️⃣ GRAFICAR CONJUNTOS DE DATOS Y FRONTERA DE DECISIÓN
# ============================================

# Separar las clases del conjunto de entrenamiento y validación
X_train_C1 = X_train[y_train == 1][:, 1:]
X_train_C2 = X_train[y_train == -1][:, 1:]
X_val_C1 = X_val[y_val == 1][:, 1:]
X_val_C2 = X_val[y_val == -1][:, 1:]

plt.figure(figsize=(7,6))
plt.scatter(X_train_C1[:, 0], X_train_C1[:, 1], color='blue', label='Clase +1 (Entrenamiento)', alpha=0.8)
plt.scatter(X_train_C2[:, 0], X_train_C2[:, 1], color='red', label='Clase -1 (Entrenamiento)', alpha=0.8)
plt.scatter(X_val_C1[:, 0], X_val_C1[:, 1], color='cyan', marker='x', label='Clase +1 (Validación)')
plt.scatter(X_val_C2[:, 0], X_val_C2[:, 1], color='orange', marker='x', label='Clase -1 (Validación)')

# Frontera de decisión f(x1,x2)=0
x_vals = np.linspace(np.min(X[:,0]), np.max(X[:,0]), 100)
y_vals = -(w[0] + w[1]*x_vals)/w[2]
plt.plot(x_vals, y_vals, 'k--', label='Frontera de decisión (LMS)')

plt.xlabel('x1')
plt.ylabel('x2')
plt.title('Datos de entrenamiento, validación y frontera de decisión (LMS)')
plt.legend()
plt.grid(True)

# Mostrar ecuación discriminante sobre la gráfica
plt.text(np.mean(X[:,0]), np.max(X[:,1])*0.9,
         f"f(x1,x2)={w[0]:+.2f}+{w[1]:+.2f}x1+{w[2]:+.2f}x2=0",
         fontsize=9, ha='center', bbox=dict(facecolor='white', alpha=0.7))
plt.show()
