from pathlib import Path
import joblib

ruta = Path("resultados/modelo_random_forest.joblib")

modelo = joblib.load(ruta)

print("Modelo cargado correctamente")
print("Tipo:", type(modelo).__name__)
print("Variables:", modelo.n_features_in_)
print("Clases:", modelo.classes_)
print("Parametros:", modelo.get_params())