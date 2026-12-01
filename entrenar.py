import argparse
import hashlib
import io
import json                    # NUEVO, si todavía no estaba importado
import subprocess              # NUEVO, si todavía no estaba importado
from pathlib import Path       # NUEVO, si todavía no estaba importado
from urllib.request import urlopen

import mlflow                  # NUEVO
import mlflow.sklearn          # NUEVO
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
    args = parser.parse_args()

    # NUEVO A: conectar con el servidor y agrupar las ejecuciones
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("Sesión 16 · Auto MPG")

    # NUEVO B: abrir un run alrededor de la llamada que ya teníamos
    with mlflow.start_run() as run:
        pipeline, maes, digest, ejemplo = entrenar(args.modelo, args.vecinos)  # MODIFICADO: sangría

        # NUEVO C: registrar decisiones y resultados
        parametros = {"modelo": args.modelo, "seed": SEED, "folds": 3}
        if args.modelo == "knn":
            parametros["vecinos"] = args.vecinos
        mlflow.log_params(parametros)
        mlflow.log_metrics({"mae_cv": float(maes.mean()), "std_cv": float(maes.std())})

        # NUEVO D: identificar código y datos; conservar el detalle de CV
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        mlflow.set_tags({"git_commit": commit, "datos_sha256": digest})
        mlflow.log_dict({"mae_por_fold": maes.tolist()}, "cv.json")

        # NUEVO E: guardar el pipeline con su código y sus dependencias
        info = mlflow.sklearn.log_model(
            pipeline, name="pipeline", code_paths=["modelo.py"],
            input_example=ejemplo, pip_requirements="requirements.txt"
        )

        # NUEVO F: preparar la referencia para la selección
        candidato = {
            "run_id": run.info.run_id, "model_uri": info.model_uri,
            "parametros": parametros, "mae_cv": float(maes.mean()),
            "datos_sha256": digest, "git_commit": commit,
            "prediccion_control": float(pipeline.predict(ejemplo)[0])
        }

    # NUEVO G: este bloque está FUERA del with, dentro de __main__
    # SUSTITUYE al print del resumen que aparecía en la versión anterior
    Path("artifacts").mkdir(exist_ok=True)
    ruta = Path("artifacts") / f"{args.modelo}_{args.vecinos}.json"
    ruta.write_text(json.dumps(candidato, indent=2))
    print("Candidato:", ruta)


