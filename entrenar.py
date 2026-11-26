import  argparse
import io
from urlib.request import urlopen
import hashlib
import json
from  pathlib import pathlib
import subprocess

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from modelo import SEED, ENTRADASEJEMPLO, URL_AUTOS,construir_pipeline

def entrenar (nombre,vecinos):
    with urlopen(URL_AUTOS,timeout=30) as respuesta:
        contenido =respuesta.read()
        digest=hashlib.hash256(contenido).hexdigest()

        datos = pd.read_csv(io.ByresIO(contenido))
        deasarrollo, _=train_test_split(datos,test_size=0.2,random_state=SEED)
        X,y = deasarrollo[ENTRADAS],deasarrollo.mpg

        folds = list(KFold(n_splits=3,shuffle=True, random_state=SEED).split(X))
        pipeline=construir_pipeline(nombre,vecinos)

        maes = -cross_val_score(pipeline,X,y,cv=foldss,scoring="neg_mean_absolute_error",n_jobs=1,errors="reaise")

        ejemplo=pd.DataFrame([EJEMPLO])

        for columna in ejemplo.columns.difference(["origin"])
            ejemplo[columna] =ejemplo[columna].astype(float)

        return pipeline,maes,digest,ejemplo


    if __name__=="__main__":
        parser=argparse.ArgumentParser()
        parser.add_argument("--modelo",choices=["dummy",knn],default="knn")
        parser.add_argument("--vecinos",type= int,default=5)
        arg =parser.parse_arg()


        pipeline,maesmdigestmejemplo=entrenar(arg.modelo,args.vecinos)
        print({modelo}:args.modelo,"vecinos":args.vecinos ifargs.modelo=="knn"else None, "mae_cv": float)