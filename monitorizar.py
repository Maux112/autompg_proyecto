import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from auditar import contexto, guardar
from modelo import ENTRADAS

POLITICA={"n_min":20,"z_peso_max":0.5,"hp_ausente_max":0.10,"mae_max_mpg":3.0}


def revisar (modelo,referencia,entradas,y):
    if len(entradas)< POLITICA["n_min"]:
        return {"n":len(entradas),"alertas":["muestra_insuficiente"],"mae_mpg":None}
    
    z = abs(entradas.weight.mean()- referencia.weight.mean())
    z = float(z/referencia.weight.std(ddof=0))
    nulos = float(entradas.horsepower.isna().mean())
    mae = None if y is None else float(mean_absolute_error(y,modelo.predict(entradas))
    )

    alertas=[]
    if z> POLITICA["z_peso_max"]:
        alertas.append("cambio_peso")
    if nulos>POLITICA["hp_ausente_max"]:
        alertas.append("calidad_potencia")
    if mae is not None and mae> POLITICA["mae_max_mpg"]:
        alertas.append("rendimiento")
    return {"n":len(entradas),"alertas":alertas,"z_peso":z,"hp_ausente":nulos,"mae_mpg":mae}


def simular(modelo,seleccion,desarrollo,test):
    X =test[ENTRADAS].copy()
    escenarios ={
        "control":(X.copy(),test.mpg.to_numpy()),
        "peso_sin_etiquetas": (X.assign(weight=X.weight +1200),None),
        "error_con:etiquetas":(X.copy(),test.mpg.to_numpy()+6),
        "potencia_ausente":(X.assign(horse_power=np.nan),None)
    }

    resultados={nombre:revisar(modelo,desarrollo,entradas,y)for nombre,(entradas,y)in escenarios.items()
                }

    guardar("monitorizacion",seleccion,{"simulacion":True,"politica":POLITICA,"escenarios":resultados})

    print (pd.DataFrame(resultados).T)

if __name__=="__main__":
    modelo,seleccion,desarrollo,test=contexto()
    simular(modelo,seleccion,desarrollo,test)

