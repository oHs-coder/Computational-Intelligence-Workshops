# ============================================
# LIMPIEZA AUTOMÁTICA DEL ENTORNO
# ============================================
try:
    from IPython import get_ipython
    get_ipython().magic('reset -sf')
except Exception:
    pass 

# LMS con transformación φ(x) = (x1^2, x2^2, 2 x1 x2)
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.model_selection import train_test_split

# -------------------------
# 1) Cargar datos
# -------------------------
data = loadmat("set2.mat")
clase1 = data['clase1']
clase2 = data['clase2']

X = np.vstack((clase1, clase2))   # shape (N, 2)
y = np.hstack((np.ones(clase1.shape[0]), -np.ones(clase2.shape[0])))

# -------------------------
# 2) Transformación φ(x)
# -------------------------
def phi_transform(X_orig):
    """
    X_orig: array (N,2) con columnas x1, x2
    Devuelve X_phi: array (N, 1 + 3) -> [1, x1^2, x2^2, 2*x1*x2]
    (incluimos bias como primera columna)
    """
    x1 = X_orig[:, 0]
    x2 = X_orig[:, 1]
    phi1 = x1**2
    phi2 = x2**2
    phi3 = 2.0 * x1 * x2
    Xphi = np.column_stack((np.ones(X_orig.shape[0]), phi1, phi2, phi3))
    return Xphi

# Construir X_phi completo
X_phi = phi_transform(X)

# -------------------------
# 3) Split 70% train / 30% val
# -------------------------
X_train_phi, X_val_phi, y_train, y_val, X_train_orig, X_val_orig = train_test_split(
    X_phi, y, X, test_size=0.3, random_state=42, stratify=y
)
# Nota: X_train_orig y X_val_orig las guardamos para graficar en el espacio original

# -------------------------
# 4) LMS en espacio φ con 3 condiciones de parada
# -------------------------
def lms_train_phi(X_train, y_train, X_val, y_val,
                  eta=0.005, max_epochs=1000, tol_error=1e-4, tol_grad=1e-6,
                  init='uniform'):
    """
    Entrena LMS en el espacio transformado.
    - X_train, X_val: con bias incluido (columnas: [1, x1^2, x2^2, 2 x1 x2])
    - init: 'uniform' => U(-1,1); 'normal' => N(0,0.1)
    Retorna: w (pesos), mse_train_hist, mse_val_hist
    """
    n_samples, n_features = X_train.shape
    if init == 'uniform':
        w = np.random.uniform(-1, 1, n_features)
    else:
        w = np.random.randn(n_features) * 0.1

    mse_train_hist = []
    mse_val_hist = []

    for epoch in range(max_epochs):
        w_prev = w.copy()
        indices = np.random.permutation(n_samples)

        # Entrenamiento online (selección aleatoria)
        for i in indices:
            xi = X_train[i]          # vector (n_features,)
            yi = y_train[i]
            y_hat = np.dot(w, xi)
            e = yi - y_hat
            w = w + eta * e * xi    # actualización LMS

        # Registrar errores (MSE) en train y val
        mse_train = np.mean((y_train - X_train.dot(w))**2)
        mse_val = np.mean((y_val - X_val.dot(w))**2)
        mse_train_hist.append(mse_train)
        mse_val_hist.append(mse_val)

        grad_norm = np.linalg.norm(w - w_prev)

        # Condiciones de parada
        if mse_train < tol_error:
            print(f"✅ Paro por MSE de entrenamiento (MSE_train={mse_train:.6f}) en época {epoch+1}")
            break
        if grad_norm < tol_grad:
            print(f"✅ Paro por gradiente (Δw={grad_norm:.2e}) en época {epoch+1}")
            break
        if epoch + 1 == max_epochs:
            print("⚠️ Se alcanzó el número máximo de épocas")

    return w, mse_train_hist, mse_val_hist

# -------------------------
# 5) Entrenar
# -------------------------
np.random.seed(0)  # reproducibilidad
w_phi, mse_train_hist, mse_val_hist = lms_train_phi(
    X_train_phi, y_train, X_val_phi, y_val,
    eta=0.1, max_epochs=10000, tol_error=1e-6, tol_grad=1e-6, init='uniform'
)

# -------------------------
# 6) Resultados numéricos
# -------------------------
print("\nPesos finales en espacio φ (orden: w0, w1, w2, w3):")
for i, wi in enumerate(w_phi):
    print(f" w[{i}] = {wi:+.6f}")

print("\nEcuación discriminante en términos de x1,x2:")
# f(x) = w0 + w1*x1^2 + w2*x2^2 + w3*(2*x1*x2)
print(f" f(x1,x2) = {w_phi[0]:+.4f} + {w_phi[1]:+.4f}*x1^2 + {w_phi[2]:+.4f}*x2^2 + {w_phi[3]:+.4f}*(2*x1*x2) = 0")

# -------------------------
# 7) Evaluación en validación (error de generalización)
# -------------------------
y_pred_val_cont = X_val_phi.dot(w_phi)           # salida continua
y_pred_val_class = np.sign(y_pred_val_cont)      # clasif por signo

error_clasif = np.mean(y_pred_val_class != y_val) * 100.0
mse_val = np.mean((y_val - y_pred_val_cont)**2)

print(f"\nError de clasificación (validación): {error_clasif:.2f} %")
print(f"MSE en validación (generalización): {mse_val:.6f}")

# -------------------------
# 8) Graficar MSE train vs val
# -------------------------
plt.figure(figsize=(7,4))
plt.plot(mse_train_hist, label='MSE entrenamiento', color='blue')
plt.plot(mse_val_hist, label='MSE validación', color='red', linestyle='--')
plt.xlabel('Épocas')
plt.ylabel('MSE')
plt.title('Evolución del MSE - entrenamiento vs validación (espacio φ)')
plt.legend()
plt.grid(True)
plt.show()

# -------------------------
# 9) Graficar fronteras (contour f(x)=0) en espacio original x1-x2
# -------------------------
# Crear una malla en el rango que cubran los datos
x1_min, x1_max = X[:,0].min() - 0.5, X[:,0].max() + 0.5
x2_min, x2_max = X[:,1].min() - 0.5, X[:,1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x1_min, x1_max, 300),
                     np.linspace(x2_min, x2_max, 300))

# Evaluar f en la malla mediante la transformación φ
# para cada punto (xx,yy) computar [1, xx^2, yy^2, 2*xx*yy] . w_phi
phi_grid = np.stack((np.ones_like(xx), xx**2, yy**2, 2*xx*yy), axis=-1)  # shape (H,W,4)
# dot product a lo largo del último eje
f_grid = np.tensordot(phi_grid, w_phi, axes=([-1],[0]))  # shape (H,W)

# Dibujar
plt.figure(figsize=(7,6))
# puntos: entrenamiento y validación en espacio original
plt.scatter(X_train_orig[y_train==1,0], X_train_orig[y_train==1,1], c='blue', label='C1 train', alpha=0.7)
plt.scatter(X_train_orig[y_train==-1,0], X_train_orig[y_train==-1,1], c='red', label='C2 train', alpha=0.7)
plt.scatter(X_val_orig[y_val==1,0], X_val_orig[y_val==1,1], c='cyan', marker='x', label='C1 val')
plt.scatter(X_val_orig[y_val==-1,0], X_val_orig[y_val==-1,1], c='orange', marker='x', label='C2 val')

# Contour f=0
cs = plt.contour(xx, yy, f_grid, levels=[0], colors='k', linewidths=2)
plt.clabel(cs, inline=True, fmt='f(x)=0', fontsize=8)

plt.xlabel('x1')
plt.ylabel('x2')
plt.title('Frontera de decisión en espacio original (modelo en φ)')
plt.legend()
plt.grid(True)
plt.show()

# -------------------------
# 10) (Opcional) Mostrar puntos mal clasificados en validación
# -------------------------
mis_idx = np.where(y_pred_val_class != y_val)[0]
if mis_idx.size > 0:
    plt.figure(figsize=(6,5))
    plt.scatter(X_val_orig[:,0], X_val_orig[:,1], c='lightgray', label='Validación (aciertos y errores)')
    plt.scatter(X_val_orig[mis_idx,0], X_val_orig[mis_idx,1], c='magenta', label='Mal clasificados', edgecolor='k')
    plt.xlabel('x1'); plt.ylabel('x2'); plt.title('Puntos mal clasificados (validación)')
    plt.legend(); plt.grid(True); plt.show()
else:
    print("No hay puntos mal clasificados en validación.")
