# autompg_proyecto

## Servicio de predicción
Entorno: source .venv/bin/activate
API: python -m uvicorn api:app --host 0.0.0.0 --port 8000 --workers 1
Contrato: /docs. Pruebas: python -m pytest -q tests
Entradas: libras, hp o null y año abreviado; salida en mpg.
Modelo: artifacts/modelo_seleccionado; identidad en seleccion.json.

## Ánalisis de modelo
Ejecutar el analisis: ejecutra pyhton audat.py; python explicar.py; python monitorizar.py
Resultados:reports/s17_*. Límites y desiciones: MODELO.md.

Test ya utilizado para diagnosticao; no reultilizar para seleccionar otro modelo.