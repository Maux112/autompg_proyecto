import argparse
import io
from urllib.request import urlopen
import hashlib

import pandas as pd
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from modelo import SEED, ENTRADAS, EJEMPLO, URL_AUTOS, construir_pipeline


def entrenar(nombre, vecinos):
    # Leemos una vez los bytes: la huella y el CSV usarán el mismo contenido.
    with urlopen(URL_AUTOS, timeout=30) as respuesta:
        contenido = respuesta.read()
    # Identificamos los bytes leídos, además de conservar la URL.
    digest = hashlib.sha256(contenido).hexdigest()
    datos = pd.read_csv(io.BytesIO(contenido))
    # Reservamos test; el guion bajo indica que aquí no lo utilizamos.
    desarrollo, _ = train_test_split(
        datos, test_size=0.20, random_state=SEED
    )
    X, y = desarrollo[ENTRADAS], desarrollo.mpg
    # Materializamos los índices para fijar los tres repartos de la CV.
    folds = list(
        KFold(n_splits=3, shuffle=True, random_state=SEED).split(X)
    )
    pipeline = construir_pipeline(nombre, vecinos)
    # La CV entrena copias: cada una aprende su propio preprocesamiento.
    maes = -cross_val_score(
        pipeline, X, y, cv=folds, scoring="neg_mean_absolute_error",
        n_jobs=1, error_score="raise"
    )
    # Ajustamos el objeto que devolveremos usando todo desarrollo.
    pipeline.fit(X, y)
    ejemplo = pd.DataFrame([EJEMPLO])
    # Unificamos el tipo de las entradas numéricas del ejemplo como float.
    for columna in ejemplo.columns.difference(["origin"]):
        ejemplo[columna] = ejemplo[columna].astype(float)
    # Devolvemos el modelo en memoria, errores por fold, huella y ejemplo.
    return pipeline, maes, digest, ejemplo


# Este bloque solo se ejecuta al lanzar el programa, no al importarlo.
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", choices=["dummy", "knn"], default="knn")
    parser.add_argument("--vecinos", type=int, default=5)
    # Leemos los argumentos escritos después de python entrenar.py.
    args = parser.parse_args()
    pipeline, maes, digest, ejemplo = entrenar(args.modelo, args.vecinos)
    print({"modelo": args.modelo, "vecinos": args.vecinos if args.modelo == "knn" else None,
           "mae_cv": float(maes.mean()), "desviacion": float(maes.std())})
