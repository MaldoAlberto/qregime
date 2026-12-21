# Auditoría y contexto de continuidad

**Actualizado:** 2026-12-21  
**Repositorio:** [MaldoAlberto/qregime](https://github.com/MaldoAlberto/qregime)  
**Alcance:** documentación y planificación visibles en GitHub, más la integración local `qregime-space`. No es una auditoría científica completa ni una ejecución de la suite del repositorio.

## Estado comprobado

- La rama `main` termina en `f045546` (14 nov 2026), con los ajustes del modelo de umbral por ruido y la auditoría de literatura.
- El plan de trabajo actual está en [#3](https://github.com/MaldoAlberto/qregime/issues/3): extender qregime hacia informes reproducibles de planificación cuántica previa a la ejecución.
- [#4](https://github.com/MaldoAlberto/qregime/issues/4) define el contrato del informe. [PR #10](https://github.com/MaldoAlberto/qregime/pull/10) está abierto como borrador y añade un esquema JSON 0.1.0-draft, un ejemplo sintético, documentación y pruebas de validación del esquema.
- Los issues #5 y #6 dependen de acordar el contrato. #7 también depende de ese acuerdo. #8 cubre validación reproducible; #9 describe etapas híbridas CPU/GPU/simulador/QPU.
- La demo local `qregime-space` instala qregime desde el commit `f045546`. Esa carpeta no es un checkout Git del repositorio principal; los cambios hechos allí no actualizan GitHub automáticamente.

## Hallazgos de auditoría

1. **La secuencia de trabajo está bien representada en los issues**, pero el siguiente paso debe ser revisar y cerrar el contrato de #4/PR #10 antes de implementar adaptadores externos o el planificador.
2. **El PR #10 es una propuesta, no una API estable.** Su esquema prueba formas locales y algunos condicionales; las referencias entre IDs, coherencia entre estado de ruta y restricciones, orden de intervalos y selección de una ruta factible se dejan para validación del planner. Esa división está documentada, pero debe mantenerse explícita al implementar #6.
3. **La validación actual del PR es acotada.** Sus pruebas comprueban que el esquema es válido, que el ejemplo lo cumple y que algunos casos inválidos se rechazan. No demuestran todavía invariantes entre objetos ni comportamiento integrado con estimadores reales.
4. **Hay una brecha entre el contexto nuevo y las prioridades antiguas de CONTRIBUTING.md.** Ese archivo aún destaca predictores ZX, validación QEC y circuitos dinámicos, mientras que el trabajo activo de planificación está en #3–#9. Mantener este handoff junto al plan evita que quien retome el proyecto empiece por una tarea antigua sin ver el roadmap vigente.
5. **La demo y la biblioteca se pueden desincronizar.** La demo fija una revisión concreta de qregime. Actualizar la dependencia debe ser un cambio deliberado después de validar la revisión objetivo; no conviene asumir que los cambios en el repositorio principal aparecen automáticamente en el Space.

## Decisiones que ya están en el plan

- El primer flujo parte de circuitos OpenQASM 2 existentes.
- El plan informa rutas cuánticas; CPU/GPU pueden ser recursos de apoyo en etapas híbridas.
- No envía trabajos a proveedores ni requiere credenciales.
- No mezcla métricas incompatibles en una puntuación opaca y no afirma ventaja cuántica a partir de estimaciones aisladas.
- Los datos ausentes o no comparables deben permanecer explícitos.

## Próxima secuencia recomendada

1. Revisar [PR #10](https://github.com/MaldoAlberto/qregime/pull/10) contra los criterios de #4. Decidir si el contrato representa bien datos ausentes, procedencia, intervalos e incertidumbre antes de tratarlo como base.
2. Completar en #4 cualquier requisito de contrato que aún no tenga ejemplo o prueba. Mantener el formato como borrador hasta revisar la propuesta.
3. Implementar #6 reutilizando el perfilado y los estimadores existentes. Añadir validación cruzada: IDs únicos, referencias válidas, estados coherentes, ruta elegida factible e intervalos ordenados.
4. Resolver #7 y #5 sobre el contrato acordado; importar resultados conservando siempre fuente, versión, unidades, parámetros y dato original.
5. Usar #8 para fijar casos de referencia y ejecutar la suite antes de ampliar integraciones. Tratar #9 como representación descriptiva de etapas, sin despacho de trabajos.
6. Al integrar cambios de qregime en la demo, actualizar su SHA fijado y comprobar que la interfaz sigue compatible.

## Comandos de continuidad

Desde un checkout limpio de GitHub:

```bash
git clone https://github.com/MaldoAlberto/qregime.git
cd qregime
git switch main
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,qec]"
pytest -q
```

Para revisar la propuesta de contrato, inspeccionar primero el diff del PR #10 y correr las pruebas de esa rama. La suite anterior establece el baseline documentado; este handoff no afirma que se haya vuelto a ejecutar.

## Límites de esta auditoría

Se revisaron el README, `pyproject.toml`, `CONTRIBUTING.md`, issues abiertos y el diff/estado del PR #10 disponibles en GitHub. No se clonó el repositorio principal ni se ejecutaron pruebas del paquete. Por eso, los hallazgos de implementación se limitan a lo visible en el diff del PR y la documentación consultada.
