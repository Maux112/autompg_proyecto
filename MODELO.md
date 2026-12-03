# Ficha Auto MPG
Revision:[fecha]. Modelo:[run_id].
Artefacto y datos: seleccion.json (model_uri y datos_sha256)
Responsibilidades:[técnico] y [responsable autorizador]

## Uso y evaluación
Uso: estimación orientativa en vehiculos hist+oricos compatibles.
Fuera de alcances: vehiculos actuales, electricos y certificación.
Contacto:weight en lb, horsepower en hp/null, año 70-82;salida mpg.
Evaluación: 318 casos de desarrollo y 80 de test; semilla seleccion.json.
MAE 1,87 mpg :RMSE 2,30;R2-SCORE 0,901
MAE por origene: eurpe 2,51(n=14),japan 1,90(n=13),usa 1,69 (n=53)
Dos grupos pequeños_revision de cobertura, sin certificacion de equidad
Permutación global y SHAP local describen el predictor;no casualidad

## Vigilacia y respuesta
Referencia: desarrollo historico. Lote simulado:80;minimo 20.
Alertar si cambio absoluto de media de peso > 0,5 desviaciones de referencia, nulos de potencia >10 %, o MAE
-Sin alertas