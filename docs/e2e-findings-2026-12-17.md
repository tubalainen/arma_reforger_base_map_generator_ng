# E2E-fynd 2026-12-17 – sammanställning

Fyra fynd från E2E-test delades ut till fyra subsessioner. Allt stoppades på begäran efter att tre av fyra var klara.

## 1. Vita vägstolpar (kantstolpar) längs större vägar – KLAR (endast issue + plan)

- Issue: https://github.com/tubalainen/arma_reforger_base_map_generator_ng/issues/590
- Omfattning: motorway / trunk (motortrafikled) / primary (riksväg).
- Planen i issuet täcker: vägklasser, avstånd anpassat efter kurvradie, sidoavstånd från vägkant, undantag (korsningar, broar, tunnlar), berörda filer och test.
- Öppen fråga: ingen kantstolpe-prefab finns i repots prefab-listor. Prefab måste letas fram och mätas i Workbench innan implementation.
- Ingen kod ändrad.

## 2. Gropar där mindre vägar ansluter till större – KLAR (endast issue)

- Issue: https://github.com/tubalainen/arma_reforger_base_map_generator_ng/issues/591
- Rotorsak:
  1. Huvudvägen delas i korsningsnoden (`stitch_ways`, `webapp/services/road_topology.py:133`).
  2. `_smooth_along` låser varje dels ändpunkt till rå DEM-höjd (punktspegling, `webapp/services/road_bed.py:278-284`).
  3. Utjämningen försvinner därför just i korsningen och DEM-svackor blir kvar som en grop i den större vägen.
- Ingen kod ändrad.

## 3. Röda "solfjädrar" längs vägar – KLAR (utredning + issue)

- Issue: https://github.com/tubalainen/arma_reforger_base_map_generator_ng/issues/589
- Slutsats: inget problem i det riktiga spelet.
  - Formerna ritas av Workbench (även i F5/Play mode) och markerar vägsegment som motorn räknar som ogiltiga ("invalid segments") vid snäva kurvor.
  - Generatorn skriver ingen röd färg till någon exportfil.
  - Verifierat tidigare i #478 på packad karta i Arma Reforger 1.9: inga röda former i spelet.
- Ingen kod ändrad.

## 4. Förtäta gatlampor (dubbelt så många, dubbelt så tätt) – AVBRUTEN

- Uppdrag: halvera avståndet mellan gatlampor för alla modeller/vägklasser och justera ev. sannolikheter/tak så att antalet faktiskt fördubblas.
- Status: subsessionen stoppades. Den hade lokala ändringar som **inte pushades**, så inget har ändrats i repot.
- Behöver göras om från början i en ny session.

## Nästa steg

- Implementera #591 (gropar) – tydlig rotorsak.
- Ta fram prefab för kantstolpar, sedan implementera #590.
- Gör om förtätningen av gatlampor.
- #589 kräver ingen åtgärd i spelet; eventuellt bara förtydligande i dokumentation.
