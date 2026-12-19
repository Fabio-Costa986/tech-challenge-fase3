# Como colaborar

## Fluxo de branches
- `main`: sempre verde (CI) e reproduzível. Ninguém faz commit direto.
- `feat/<tema>`, `fix/<tema>`, `docs/<tema>`, `exp/<hipótese>`: uma mudança por branch.
- Toda mudança entra por **pull request** com o template preenchido e ao menos uma revisão.
- Experimentos que não viram produto ficam documentados no PR (fechado) e, se mudarem uma decisão,
  num ADR com status "rejeitado".

## Mensagens de commit
Convenção `tipo(escopo): resumo` no imperativo, por exemplo:
`feat(modeling): adiciona calibração isotônica em OOF`, `fix(data): portão de plausibilidade INEP`.

## Decisões analíticas
Toda decisão que muda dados, features, validação ou interpretação ganha um ADR em `docs/adr/`
(contexto, decisão, alternativas, consequências). O PR referencia o ADR.

## Antes de abrir o PR
```bash
python -m ruff check src tests app
python -m pytest
python -m src all          # se mudou dados, features ou modelo
```
