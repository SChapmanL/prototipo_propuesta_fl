# Guion de la presentación de la propuesta

Curso: Propuesta de Investigación, sección 856, Universidad de Lima.
Integrantes: Ariana Belén Blanco Quintana y Sebastián Ricardo Chapman López.
Duración prevista: 12 a 14 minutos, más preguntas.

Las cifras salen de `docs/02`, `docs/08` y `docs/10`. Estado al 18 de noviembre de 2026. Si algo cambió después, actualiza la cifra antes de presentar.

Los objetivos y la pregunta de investigación no están escritos en el repositorio. Los de este guion son una propuesta derivada del título. Ajústalos al texto oficial de su documento.

## Reparto sugerido

| Bloque | Diapositivas | Quién | Tiempo |
|---|---|---|---|
| Apertura y problema | 1 a 4 | Ariana | 3 min |
| Metodología y datos | 5 a 7 | Ariana | 3 min |
| Federación | 8 a 9 | Sebastián | 3 min |
| Resultados preliminares | 10 a 11 | Ariana y Sebastián | 2 min |
| Limitaciones, próximos pasos y cierre | 12 a 14 | Sebastián | 2 a 3 min |

---

## Diapositiva 1. Título

**En pantalla:** título, integrantes, curso, asesor.

**Ariana:**
"Buenos días. Somos Ariana Blanco y Sebastián Chapman.
Presentamos nuestra propuesta: Evaluación del aprendizaje federado para la detección de neumonía en radiografías de tórax bajo escenarios de distribución heterogénea de datos.
Nuestro asesor técnico es el profesor Cesar Huarachi."

## Diapositiva 2. Problema

**En pantalla:** tres ideas. Neumonía y radiografía. Datos médicos dispersos. Privacidad.

**Ariana:**
"La radiografía de tórax es una herramienta común para apoyar el diagnóstico de neumonía.
Los modelos de aprendizaje profundo necesitan muchos datos para funcionar bien.
Pero los datos médicos están repartidos entre instituciones.
Compartir imágenes de pacientes tiene restricciones de privacidad.
Además, cada institución tiene datos distintos. Cambian los equipos, los pacientes y la proporción de casos.
A esto se le llama distribución heterogénea, o no IID."

## Diapositiva 3. Aprendizaje federado

**En pantalla:** diagrama. Un servidor al centro. Dos clientes. Flechas de pesos, no de imágenes.

**Ariana:**
"El aprendizaje federado propone otra forma de entrenar.
Cada institución entrena el modelo con sus propios datos.
Solo envía los parámetros del modelo a un servidor.
El servidor combina esos parámetros y devuelve un modelo global.
Las imágenes nunca salen del cliente.
El algoritmo base se llama FedAvg. Promedia los pesos de cada cliente, ponderados por cuántos ejemplos de entrenamiento tiene."

## Diapositiva 4. Pregunta y objetivos

**En pantalla:** pregunta, objetivo general y tres específicos.

**Ariana:**
"Nuestra pregunta es: ¿cómo cambia el desempeño de un modelo federado para detectar neumonía cuando los datos de los clientes son heterogéneos?
El objetivo general es evaluar el aprendizaje federado para esta tarea bajo distintas distribuciones de datos.
Los objetivos específicos son tres.
Primero, construir un prototipo federado reproducible con dos clientes.
Segundo, comparar el modelo federado con modelos entrenados solo con datos locales.
Tercero, medir el efecto de escenarios no IID sobre el desempeño."

## Diapositiva 5. Diseño del prototipo

**En pantalla:** stack en una fila. CheXpert Plus, ResNet50, TensorFlow/Keras, Flower, FedAvg. Debajo: dos clientes, un servidor, una PC con CPU y 32 GB de RAM.

**Ariana:**
"Siguiendo la recomendación del asesor, empezamos con un dataset, una arquitectura y un algoritmo.
El dataset es CheXpert Plus, de Stanford.
El modelo es ResNet50 preentrenada en ImageNet, con TensorFlow y Keras.
La coordinación federada usa Flower con FedAvg.
Simulamos dos clientes y un servidor en una sola PC, sin GPU.
Empezamos en CPU. Evaluaremos GPU según los tiempos medidos."

## Diapositiva 6. Datos y selección

**En pantalla:** embudo. 223 462 registros. 8 556 imágenes elegibles. Unos 6 300 pacientes elegibles. 800 seleccionados. 400 por clase.

**Ariana:**
"De CheXpert Plus tomamos solo adultos, vistas frontales y una imagen por paciente.
La etiqueta es Pneumonia. Usamos solo los valores 1 y 0.
Excluimos los valores inciertos y los vacíos. No los convertimos en negativos.
Esto es importante. La mayoría de registros no tiene etiqueta de neumonía.
Seleccionamos 800 pacientes, 400 por clase, con semilla 42.
La selección es reproducible. La regeneramos y obtuvimos los mismos archivos byte a byte."

## Diapositiva 7. Validación y preprocesamiento

**En pantalla:** 800 de 800 DICOM válidos, 0 fallos. Particiones 280/60/60 por cliente. Política de intensidad en cinco pasos.

**Ariana:**
"Descargamos y validamos los 800 archivos DICOM. Los 800 pasaron todos los controles. No hubo fallos ni sustituciones.
Luego separamos por paciente. Cada cliente tiene 280 imágenes de entrenamiento, 60 de validación y 60 de prueba, con balance 50/50.
Ningún paciente aparece en dos clientes ni en dos particiones.
Para el preprocesamiento medimos los 800 archivos. Encontramos profundidades de bits distintas e imágenes en negativo.
Por eso definimos una sola política. Recorte por percentiles, inversión de las imágenes en negativo y redimensión a 224 por 224.
Revisamos visualmente que ninguna imagen quedara invertida."

## Diapositiva 8. Cómo funciona una ronda federada

**En pantalla:** secuencia numerada. 1 servidor envía pesos. 2 cada cliente entrena. 3 cliente devuelve pesos y número de ejemplos. 4 servidor aplica FedAvg. 5 guarda el modelo global.

**Sebastián:**
"Ahora explico la parte federada.
En cada ronda, el servidor envía los mismos pesos globales a los dos clientes.
Cada cliente entrena con su partición local.
Después devuelve sus pesos y cuántos ejemplos usó.
El servidor calcula el promedio ponderado y guarda el modelo global de esa ronda.
En CPU ejecutamos los clientes uno después del otro.
Eso no cambia el resultado. El segundo cliente no hereda los pesos del primero. Ambos parten del mismo modelo global."

## Diapositiva 9. Cómo verificamos la federación

**En pantalla:** tabla corta. Huellas iguales en ambos clientes. Diferencia FedAvg ponderado igual a 0,0. Diferencia con promedio simple 0,00016.

**Sebastián:**
"Verificamos la coordinación con un componente de prueba y datos sintéticos.
Dos rondas, dos clientes, cero fallos.
Calculamos una huella numérica de los pesos. Los dos clientes recibieron la misma huella en cada ronda.
Además, recalculamos FedAvg a mano, fuera de Flower.
La diferencia con el modelo de la ronda uno fue cero.
Con un promedio simple, la diferencia no fue cero.
Esto confirma que el servidor pondera por número de ejemplos, como define FedAvg.
Aclaro que estos resultados prueban coordinación. No son resultados de detección de neumonía."

## Diapositiva 10. Resultados preliminares del modelo local

**En pantalla:** tabla de referencias locales con AUROC de validación entre 0,49 y 0,59. Curva por épocas: train sube a 0,84, validación queda en 0,54.

**Ariana:**
"Antes de federar, entrenamos un modelo por cliente solo con sus datos.
Estas son las referencias locales. Usamos validación. La prueba sigue reservada.
El AUROC de validación está entre 0,49 y 0,59. Eso equivale al azar.
Buscamos la causa con experimentos.
Con 60 épocas, el AUROC de entrenamiento sube a 0,84. El de validación se queda en 0,54.
Es sobreajuste. El modelo memoriza 280 imágenes, pero no generaliza a pacientes nuevos.
Descartamos la tasa de aprendizaje como causa. Descongelar más capas tampoco ayudó."

## Diapositiva 11. Qué significa este resultado

**En pantalla:** dos mensajes. El pipeline funciona de extremo a extremo. El volumen de datos limita el aprendizaje.

**Sebastián:**
"Este resultado no dice nada todavía sobre el aprendizaje federado.
Dice que esta configuración, con este volumen de datos, no generaliza.
Si la referencia local y la federación quedan ambas en el azar, la federación no aporta. Y así lo reportaremos.
Lo positivo es que todo el pipeline funciona. Datos, modelo, entrenamiento y federación.
Ahora sabemos qué palanca mover."

## Diapositiva 12. Alcance y limitaciones

**En pantalla:** cuatro viñetas.

**Sebastián:**
"Queremos ser claros con el alcance.
Primero, los dos clientes son particiones de una sola fuente. No representan dos hospitales reales.
Segundo, todo corre en una PC. Eso da separación lógica, no aislamiento institucional.
Tercero, la etiqueta viene de informes de radiología. No es una confirmación clínica.
La clase cero no significa radiografía sana.
Cuarto, validar un DICOM es un control técnico. No es validación clínica."

## Diapositiva 13. Próximos pasos

**En pantalla:** lista numerada.

**Sebastián:**
"Estos son los siguientes pasos, en orden.
Uno. Ampliar la muestra. Había más de 6 000 pacientes elegibles. Podemos crecer con las mismas reglas de selección.
Dos. Elegir el mejor modelo con validación. El servidor ya guarda un modelo por ronda.
Tres. Agregar aumento de datos y regularización para reducir el sobreajuste.
Cuatro. Conectar el modelo real de Ariana a la federación y ejecutar rondas con radiografías.
Cinco. Construir escenarios no IID. Cambiaremos solo la distribución de entrenamiento y mantendremos fijas validación y prueba.
Al final usaremos la prueba una sola vez, para la evaluación final."

## Diapositiva 14. Cierre

**En pantalla:** pregunta de investigación y "Gracias".

**Sebastián:**
"En resumen, tenemos un prototipo federado reproducible.
Los datos están validados y separados por paciente.
La federación está verificada.
El modelo todavía no generaliza, y ya conocemos la causa.
Nuestro siguiente objetivo es lograr un modelo local que aprenda y luego medir el efecto de la heterogeneidad.
Gracias. Quedamos atentos a sus preguntas."

---

## Preguntas probables y respuestas cortas

**¿Por qué CheXpert Plus y no otro dataset?**
Tenemos acceso a sus DICOM y etiquetas. Se consideraron VinDr-CXR y RSNA.

**¿Por qué solo 800 pacientes?**
Fue una cifra para la prueba técnica, no un cálculo de potencia. Hoy sabemos que no basta y proponemos ampliarla.

**¿Por qué excluyen los -1 y los vacíos?**
Son inciertos o no mencionan neumonía. Convertirlos en 0 agregaría negativos falsos.

**¿Esto protege la privacidad?**
El diseño no intercambia imágenes. Pero en una sola PC solo hay separación lógica. No evaluamos ataques ni privacidad formal.

**¿FedAvg intercambia gradientes?**
No. Intercambia pesos, ponderados por el número de ejemplos de entrenamiento.

**¿Por qué no usan GPU?**
El equipo confirmado no tiene GPU. Con la base congelada, una época tarda unos 7 segundos en CPU. Evaluaremos GPU si los tiempos crecen.

**¿Por qué los clientes no tienen la misma proporción AP y PA?**
La vista no se controló al muestrear. Lo tenemos registrado para interpretar diferencias entre clientes.

## Recomendaciones para ensayar

- Ensayen con cronómetro. Si pasan de 14 minutos, recorten la diapositiva 11.
- Usen siempre los mismos términos. Cliente, servidor, ronda, modelo global, referencia local.
- No digan "el modelo detecta neumonía". Digan "el prototipo está diseñado para detectar neumonía".
- Revisen que cada cifra de las diapositivas coincida con este guion.
