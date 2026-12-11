# Studiegids: Vector Search from Scratch

*Voorbereiding op technische interviews over dit project.*

---

## 0. Pitch

### 30 seconden

Ik heb een vector search engine gebouwd in Python, helemaal from scratch. Drie
indextypen: exact search, HNSW en IVF-Flat, met een eerlijke benchmark tegen hnswlib
(C++). De recall-curves zijn identiek — hnswlib is 3-4× sneller door C++/SIMD, en
dat verschil kan ik uitleggen vanuit profiling. Er zit een FastAPI service bij, een
CLI, en een interactieve showcase site die HNSW-zoekpaden animeert.

### 2 minuten

Dit project bewijst dat ik de *internals* van vector search snap, niet alleen de API.
Ik heb drie indextypen geïmplementeerd achter één Python protocol: flat (exact), HNSW
en IVF-Flat. HNSW volgt het originele paper (Malkov & Yashunin, 2016) met beide
buurselectieregels — simple en heuristic. IVF gebruikt k-means++ voor clustering.

De benchmark vergelijkt mijn code met hnswlib op Fashion-MNIST (784-D, 20k vectoren)
en GloVe-25 (25-D, 100k vectoren). Mijn heuristic HNSW haalt 0.997 recall@10 bij ef=40 op Fashion-MNIST — identiek
aan hnswlib. Het snelheidsverschil (3-4× op 784-D, ~10× op 25-D) komt doordat mijn
graph traversal in Python draait terwijl alleen de distance berekening in NumPy zit.
Dat heb ik bevestigd met cProfile.

Er zijn ook vier extensies: filtered search (pre- vs post-filter), product quantisation
(5.7× compressie bij 0.86 recall), een semantisch zoekdemo met sentence-transformers,
en tombstone deletes met gemeten recall-degradatie.

Alles is reproduceerbaar: `scripts/reproduce.sh` draait tests, benchmark en plots in
één commando. 105 tests, ruff + mypy clean, 15 ADRs met afgewogen alternatieven.

---

## 1. Wat is een vectorindex en waarom heb je er één nodig?

Een **vector embedding** is een array van floats die een item (beeld, woord, document)
representeert in een continue ruimte. Vergelijkbare items liggen dichtbij in die ruimte.
Om de k meest vergelijkbare items te vinden voor een query moet je afstanden berekenen.

**Brute force** (flat search) berekent de afstand tot elk item — O(n·d) per query. Bij
60.000 vectoren van 784 dimensies (Fashion-MNIST) levert dit ~85 queries per seconde op.
Dat is te traag voor real-time toepassingen met miljoenen vectoren.

**Approximate nearest neighbour** (ANN) algoritmen ruilen een kleine hoeveelheid
nauwkeurigheid in voor veel hogere snelheid. In dit project:
- **HNSW** bereikt 0.997 recall@10 bij 813 QPS (heuristic, ef=40)
- **IVF-Flat** bereikt 0.966 recall@10 bij 407 QPS (nprobe=8)

## 2. Hoe werkt HNSW?

HNSW bouwt een **gelaagde proximity graph**:

1. **Lagen**: elke node krijgt een willekeurig level (exponentiële verdeling, parameter
   mL = 1/ln(M)). Hoe hoger het level, hoe minder nodes — dit creëert "express lanes".
2. **Insert** (Algoritme 1): navigeer greedy van het entry point naar beneden. Op elke
   laag: zoek de dichtste buren met beam search, verbind de nieuwe node.
3. **Buurselectie**: "simple" (Algoritme 3) houdt de M dichtste. "Heuristic" (Algoritme 4)
   selecteert buren die ook ver uit elkaar liggen — dit bevordert diversiteit en kortere
   zoekpaden.
4. **Search** (Algoritme 5): begin bij het entry point. Greedy descent op de bovenste lagen
   (beam width = 1). Beam search op laag 0 met `ef_search` kandidaten. Retourneer de
   k dichtste.

### Parameters
- **M** = max verbindingen per node per laag. Laag 0 gebruikt M0 = 2·M.
- **ef_construction** = beam width tijdens insert. Meer = beter graph, langzamer bouwen.
- **ef_search** = beam width tijdens query. Meer = hogere recall, langzamer zoeken.

### Resultaten in dit project
Bij M=16, ef_construction=100 op Fashion-MNIST 20k:
- De graph heeft 3 lagen: 20.000 / ~1.200 / ~75 nodes
- Heuristic bereikt recall 1.0 bij ef=320 (169 QPS)
- Simple bereikt recall 0.988 bij ef=320 (173 QPS)
- Heuristic bouwt 2.6× sneller (131s vs 345s)

## 3. Hoe werkt IVF-Flat?

IVF partitioneert de vectorruimte in clusters met **k-means**:

1. **Training**: k-means++ initialisatie, Lloyd iteraties. `nlist = round(4·√n)` clusters.
2. **Insert**: wijs elke vector toe aan de dichtstbijzijnde centroïde.
3. **Search**: vind de `nprobe` dichtstbijzijnde centroïden, doorzoek hun inverted lists.

### Tradeoff
- nprobe=1: snelst maar laagste recall (0.501)
- nprobe=64: langzaamst maar bijna exact (0.9999)
- nprobe=8 is een goed compromis: 0.966 recall, 407 QPS

## 4. Afstandsmaten

| Maat | Formule | Gebruik |
|------|---------|---------|
| Squared L2 | Σ(aᵢ - bᵢ)² | Fashion-MNIST (euclidisch) |
| Angular | 1 - dot(â, b̂) | GloVe-25 (cosine similarity) |
| Inner product | -dot(a, b) | Ranking op relevantie |

**Keuze** (ADR-004): intern squared L2 (geen sqrt nodig voor vergelijking), sqrt alleen
bij output. Ties worden gebroken op interne index (stable sort).

## 5. Benchmark: wat bewijzen de getallen?

### Wat de benchmark wel laat zien
- Onze HNSW heeft **dezelfde recall-curve** als hnswlib (C++). Dit bevestigt correctheid.
- Heuristic selectie is **strikt beter** dan simple: hogere recall én snellere build.
- IVF bereikt hoge recall maar heeft **hoge p95 latency** door grote inverted lists.

### Wat de benchmark niet laat zien
- Absolute QPS op productie-hardware (we draaien op een gedeelde cloud VM)
- Schaalgedrag boven 20k vectoren
- Multi-threaded performance
- Geheugengebruik per index

### Waarom is hnswlib 3-4× sneller?
- C++ met SIMD distance berekeningen vs. Python loops met NumPy batches
- Onze graph traversal is in Python; alleen de afstandsberekening is in NumPy
- De kloof zou kleiner worden met een Cython/C extensie voor de graph loop

## 6. Service-architectuur

### Waarom flat en HNSW, niet IVF?
IVF vereist een training stap (k-means op alle vectoren) voordat queries werken. Dit past
niet bij een insert-as-you-go API waar vectoren per batch binnenkomen.

### Request flow
1. `POST /collections/images/query {"vector": [...], "k": 5}`
2. FastAPI valideert met Pydantic (QueryRequest)
3. Dimensie-check en finiteness-check op de vector
4. `store.query()` → `index.search(vector, k)` (geen lock voor reads)
5. Resultaten koppelen met metadata, retourneer als JSON

### Persistentie
Elke succesvolle write slaat de hele collectie op (O(n) per write). Simpel maar duur bij
grote collecties. Voor productie: append-only writes met periodieke compactie.

### Concurrency
Eén `threading.Lock` per collectie. Writes zijn geserialiseerd, reads niet.
Verbetering: read-write lock, asyncio.Lock, sharding.

## 7. Ontwerpbeslissingen (ADRs)

| # | Beslissing | Gekozen | Afgewezen | Anders als... |
|---|-----------|---------|-----------|---------------|
| 1 | Taal en stack | Python 3.12 + NumPy | Rust/C++ | Snelheid prioriteit was boven leesbaarheid |
| 2 | Teststrategie | Vier lagen | Alleen unit + integratie | Project kleiner was (< 500 regels) |
| 3 | Subsets | First-N rule | Random sample met seed | Reproduceerbaarheid niet voldoende was |
| 4 | Afstanden | Squared L2 intern | True L2 overal | Gebruikers de echte afstand nodig hadden |
| 5 | HNSW datastructuur | Python lists | CSR arrays in geheugen | Performance de hoofddoelstelling was |
| 6 | Buurselectie | Beide (simple + heuristic) | Alleen heuristic | Tijdsdruk de vergelijking onmogelijk maakte |
| 7 | IVF parameters | nlist = 4·√n | Vaste nlist | Dataset grootte sterk varieerde |
| 8 | Benchmark | Custom runner | ann-benchmarks Docker | Vergelijkbaarheid met externe resultaten belangrijker was |
| 9 | Persistentie | meta.json + arrays.npz | Pickle | Leesbaarheid niet nodig was |
| 10 | Service scope | Flat + HNSW | Alle drie | IVF's train-stap in een API paste |
| 11 | Site | Vanilla HTML/CSS/JS | React SPA | Meer dan 3 interactieve secties nodig waren |

## 8. Interviewvragen (20 met modelantwoorden)

**V1: Leg HNSW uit in één minuut.**
A: HNSW is een gelaagde graph voor approximate nearest neighbour search. Bovenste lagen
hebben weinig nodes en fungeren als snelwegen. De onderste laag verbindt alle nodes dicht
bij elkaar. Een query begint bovenaan (greedy, één kandidaat) en eindigt onderaan (beam
search, ef kandidaten). De tradeoff is ef_search: meer kandidaten = hogere recall, maar
langzamer. In mijn benchmark haalt heuristic HNSW 0.997 recall@10 bij ef=40.

**V2: Wat is het verschil tussen simple en heuristic selectie?**
A: Simple houdt de M dichtste buren. Heuristic houdt buren die ook ver van elkaar liggen
— dit vermijdt redundante verbindingen naar dezelfde cluster en bevordert verbindingen
die "reiken" naar andere delen van de ruimte. Op Fashion-MNIST: heuristic haalt +3.3%
recall bij ef=10 én bouwt 2.6× sneller (131s vs 345s).

**V3: Waarom niet gewoon FAISS gebruiken?**
A: FAISS is de juiste keuze voor productie. Dit project is een leeroefening om te begrijpen
*hoe* vectordatabases intern werken. Door de algoritmen zelf te implementeren kan ik uitleggen
waarom HNSW werkt, niet alleen hoe je het aanroept.

**V4: Hoe zou je dit schalen naar 100M vectoren?**
A: (1) Product quantisation voor geheugenreductie — ik heb PQ geïmplementeerd en 5.7×
compressie gemeten. (2) Sharding over meerdere machines. (3) Disk-based indexes (DiskANN).
(4) GPU voor distance berekeningen. (5) Betere concurrency (lock-free reads, append-only
writes).

**V5: Wat zou je anders doen als je opnieuw begon?**
A: (1) Cython voor de graph traversal loop — dat is de bottleneck volgens mijn profiling.
(2) CSR arrays direct in het geheugen in plaats van Python lists. (3) Een streaming API
voor de service (SSE). (4) Multi-threaded benchmark. (5) Meer datasets (SIFT, Deep1M).

**V6: Waarom is jouw HNSW 3-4× langzamer dan hnswlib?**
A: Ik heb het geprofileerd met cProfile op 200 queries. De top functies zijn allemaal
Python-level graph bookkeeping: de heap operaties, visited-set checks, en list lookups.
De eigenlijke afstandsberekening zit in NumPy en is snel. hnswlib doet alles in C++ met
SIMD. Op 25-D data (GloVe) is de kloof zelfs ~10× omdat de goedkope distances de Python
overhead nog meer blootleggen.

**V7: Hoe werkt k-means++ initialisatie en waarom is het beter dan random?**
A: k-means++ kiest de eerste centroïde random. Elke volgende centroïde wordt gekozen met
een kans proportioneel aan het kwadraat van de afstand tot de dichtstbijzijnde bestaande
centroïde. Dit spreidt de initiële centroïden goed uit. Random initialisatie kan clusters
missen of twee centroïden in dezelfde cluster plaatsen.

**V8: Wat is recall@k precies en waarom is het de juiste metric hier?**
A: recall@k = |returned ∩ true top-k| / k, gemiddeld over alle queries. Bij k=10 en
recall 0.95 vinden we gemiddeld 9.5 van de 10 echte buren. Het is de standaardmetric voor
ANN benchmarks (ook op ann-benchmarks.com) omdat het direct meet hoeveel nauwkeurigheid je
verliest voor snelheid.

**V9: Waarom gebruik je squared L2 intern in plaats van echte L2?**
A: Squared L2 geeft dezelfde ranking als L2 (monotone transformatie), dus voor het vinden
van buren maakt het niet uit. We besparen een sqrt per vergelijking — bij 20.000 vectoren
en ef=320 zijn dat honderdduizenden berekeningen per query. We doen sqrt alleen bij output
naar de gebruiker. (ADR-004)

**V10: Hoe weet je dat jouw implementatie correct is?**
A: Drie bewijzen: (1) Op kleine datasets (ef ≥ n) retourneert HNSW exact dezelfde resultaten
als brute force — getest met Hypothesis. (2) De recall-curve matcht die van hnswlib bij
dezelfde parameters (0.997 vs 0.998 bij ef=40). (3) Structurele invarianten zijn getest:
max degree, geen self-links, determinisme bij dezelfde seed, bereikbaarheid.

**V11: Leg het verschil uit tussen pre-filter en post-filter bij vector search.**
A: Pre-filter sluit vectoren uit vóór de zoekopdracht. Voordeel: geen berekeningen op
irrelevante vectoren. Nadeel: bij HNSW verstoort het de graph-connectiviteit — recall daalt
van 0.993 naar 0.938 bij 10% selectiviteit. Post-filter zoekt met over-fetch (grotere ef)
en filtert daarna. Nadeel: meer werk. Voordeel: graph-connectiviteit blijft intact, recall
> 0.99 bij alle selectiviteiten. (ADR-012)

**V12: Wat is product quantisation en wanneer gebruik je het?**
A: PQ splitst elke D-dimensionele vector in M sub-vectoren en codeert elk als 1 byte via
geleerde codebooks (k-means per sub-ruimte). Resultaat: D×4 bytes → M bytes per vector.
In mijn implementatie: 5.7× compressie bij 0.862 recall. Je gebruikt PQ wanneer geheugen
de bottleneck is, typisch bij miljoenen vectoren. In de praktijk combineer je het met IVF
of HNSW re-ranking voor hogere recall.

**V13: Hoe werkt ADC (Asymmetric Distance Computation)?**
A: Bij ADC wordt de query-vector *niet* gekwantiseerd. In plaats daarvan bereken je een
lookup-tabel: voor elke sub-ruimte de afstand van de query-sub-vector tot alle K centroïden
(M×K entries). De afstand tot een opgeslagen vector is dan de som van M table lookups — zeer
snel (M adds) en nauwkeuriger dan symmetric DC waar ook de query wordt gekwantiseerd.

**V14: Waarom heeft IVF een trainingsstap en HNSW niet?**
A: IVF verdeelt de ruimte in Voronoi-cellen via k-means — daarvoor moet je de verdeling van
alle vectoren kennen. HNSW bouwt incrementeel: elke nieuwe vector wordt ingevoegd door de
graph te doorzoeken en verbindingen te leggen. Je kunt vectoren toevoegen zonder iets te
weten over toekomstige vectoren.

**V15: Wat is de invloed van tombstone deletes op HNSW recall?**
A: Verwijderde nodes worden gemarkeerd maar hun links blijven in de graph (voor
connectiviteit). Zoekpaden gaan nog door verwijderde nodes maar ze komen niet in de
resultaten. Bij 50% verwijderd: recall daalt slechts 2.2% (van 0.968 naar 0.946). Maar bij
80% verwijderd: recall zakt naar 0.765 — een "klif" omdat er te weinig levende nodes over
zijn. Dan is compactie (herbouw) nodig.

**V16: Hoe garandeer je reproduceerbaarheid in je benchmark?**
A: Vier maatregelen: (1) vaste seeds voor alle random operaties, (2) deterministische
tie-breaking op interne index, (3) exact gepinde dependencies (uv.lock), (4) environment
metadata bij elke run (CPU, RAM, load average, git commit, Python/NumPy versies).
`scripts/reproduce.sh` herhaalt alles in één commando.

**V17: Wat is het verschil tussen je service en een echte vector database?**
A: Mijn service is een leerproject met opzettelijke beperkingen: (1) geen crash-safe storage
(O(n) write per insert, geen WAL), (2) single-process met threading.Lock per collectie,
(3) geen replicatie of sharding, (4) geen updates (alleen insert + delete via tombstones).
Een productiesysteem zoals Milvus, Weaviate of Qdrant heeft WAL, distributed consensus,
streaming inserts, en automatische compactie.

**V18: Hoe werkt de showcase site en waarom JavaScript maar geen Python?**
A: De site toont HNSW-zoekpaden als animatie. De traces komen uit mijn Python-implementatie
(via een trace callback in hnsw.search()) en zijn opgeslagen als JSON. JavaScript leest en
animeert ze. Er draait geen Python in de browser. Dit is betrouwbaarder dan simulatie: je
ziet *exact* wat het algoritme deed, geen benadering.

**V19: Hoe test je een ANN-algoritme grondig?**
A: Vier lagen: (1) unit tests op kleine hand-berekende datasets (6 punten, bekende buren),
(2) property tests met Hypothesis (als ef ≥ n, dan exact resultaat), (3) structurele
invarianten (max degree, geen duplicaten, bereikbaarheid, determinisme), (4) data tests
op echte datasets (recall-threshold). Plus: vergelijking met referentie-implementatie
(hnswlib). In totaal 105 tests.

**V20: Hoe verhoudt dit project zich tot RAG systemen?**
A: RAG (Retrieval-Augmented Generation) gebruikt vector search als retrieval-stap: tekst
wordt ge-embed, opgeslagen in een vectorindex, en bij een vraag worden de k meest relevante
chunks opgehaald als context voor het taalmodel. Mijn project implementeert precies die
vectorindex. De semantic search demo toont dit: 30 zinnen ge-embed met all-MiniLM-L6-v2,
doorzocht via de service, met de dichtstbijzijnde zinnen als resultaat.

## 9. Zwakke punten en hoe je ze bespreekt

**Punt 1: Pure Python is traag.**
Zeg: "Dat klopt, en ik heb het gemeten. Hnswlib is 3-4× sneller op 784-D en ~10× op 25-D.
De bottleneck is de Python graph traversal, niet de afstandsberekening (die zit in NumPy).
Met Cython voor de inner loop zou de kloof veel kleiner worden. Ik heb bewust voor Python
gekozen zodat de code leesbaar en verklaarbaar is."

**Punt 2: Fashion-MNIST beperkt tot 20k vectoren.**
Zeg: "Het budget voor een benchmark op deze VM was 20 minuten. HNSW build op 20k
Fashion-MNIST (784-D) duurt ~345s (simple). Extrapolatie naar 60k geeft ~30 min — buiten
budget. GloVe-25 (25-D) draait wél op 100k vectoren, want lagere dimensie is sneller.
De algoritmen zelf schalen naar miljoenen: HNSW is O(n log n) build, O(log n) query.
De beperking is de hardware, niet het ontwerp."

**Punt 3: Geen FAISS vergelijking.**
Zeg: "faiss-cpu werkt niet met NumPy 2.x (numpy.distutils is verwijderd). Ik heb het
gedocumenteerd als beperking. hnswlib geeft dezelfde vergelijking: identieke recall-curve,
meetbaar snelheidsverschil door C++/SIMD."

**Punt 4: Geen crash-safe storage.**
Zeg: "Bewuste keuze voor een leerproject (ADR-010). Elke write slaat de hele collectie op
(O(n)). Voor productie zou ik write-ahead logging en append-only storage gebruiken. Ik kan
uitleggen *waarom* dat nodig is en *hoe* het werkt."

## 10. Getallen om te kennen

| Wat | Getal | Bron |
|-----|-------|------|
| Fashion-MNIST flat QPS | 85 | `bench/results/fashion-mnist/results.json` |
| HNSW heuristic recall@10 (ef=40) | 0.997 | idem |
| HNSW heuristic QPS (ef=40) | 813 | idem |
| hnswlib QPS (ef=40) | 2.792 | idem |
| Snelheidskloof Fashion-MNIST | 3-4× | idem |
| Snelheidskloof GloVe-25 | ~10× | `bench/results/glove-25/results.json` |
| GloVe-25 heuristic recall@10 (ef=40) | 0.957 | idem |
| GloVe-25 heuristic QPS (ef=40) | 1.397 | idem |
| GloVe-25 hnswlib QPS (ef=40) | 13.538 | idem |
| HNSW build (heuristic, 20k FMNIST) | 131s | `bench/results/fashion-mnist/results.json` |
| HNSW build (heuristic, 100k GloVe) | 290s | `bench/results/glove-25/results.json` |
| HNSW build (simple, 20k) | 345s | `bench/results/fashion-mnist/results.json` |
| IVF recall@10 (nprobe=8) | 0.966 | idem |
| PQ compressie ratio | 5.7× | `bench/results/pq/results.json` |
| PQ recall@10 | 0.862 | idem |
| Tombstone cliff | 80% deletes → 0.765 recall | `bench/results/deletes/results.json` |
| Post-filter vs pre-filter | 0.993 vs 0.938 | `bench/results/filtered/results.json` |
| Totaal tests | 103 | `pytest` |
| Totaal ADRs | 15 | `docs/decisions/` |

## 11. Demoscript

### Stap 1: Tests en lint (30 seconden)
```bash
uv run pytest -q
# Verwacht: 103 passed
uv run ruff check . && uv run mypy src
# Verwacht: All checks passed, no issues found
```
Zeg: "105 tests in vier lagen: unit, fixture, interface, en data tests op echte datasets."

### Stap 2: Quick benchmark (60 seconden)
```bash
uv run python bench/run_benchmark.py --config bench/configs/quick.json
```
Verwacht: resultaten voor flat, hnsw_simple, hnsw_heuristic, ivf op synthetische data.
Zeg: "Dit is de CI-modus op synthetische data. De echte benchmark draait op Fashion-MNIST
(20k, 784-D) en GloVe-25 (100k, 25-D) en duurt ~30 minuten."

### Stap 3: Service starten (live demo)
```bash
uv run uvicorn vecsearch.service.app:app --port 8000 &
# Collectie aanmaken
curl -X POST http://localhost:8000/collections \
  -H 'Content-Type: application/json' \
  -d '{"name":"demo","dim":4,"metric":"l2","index":"hnsw"}'
# Vectoren invoegen
curl -X POST http://localhost:8000/collections/demo/vectors \
  -H 'Content-Type: application/json' \
  -d '{"items":[{"id":"a","vector":[1,0,0,0]},{"id":"b","vector":[0,1,0,0]}]}'
# Zoeken
curl -X POST http://localhost:8000/collections/demo/query \
  -H 'Content-Type: application/json' \
  -d '{"vector":[1,0.1,0,0],"k":2}'
```
Verwacht: vector "a" als eerste resultaat (dichtstbij [1,0.1,0,0]).
Zeg: "De service ondersteunt flat en HNSW collecties met automatische persistentie."

### Stap 4: Showcase site
```bash
uv run python -m http.server -d site 8080
# Open http://localhost:8080 in de browser
```
Zeg: "De site animeert echte HNSW-zoekpaden uit mijn implementatie. De traces zijn
geëxporteerd via een callback, niet gesimuleerd in JavaScript."

## 12. Oefeningen met antwoorden

### Oefening 1: Handmatige recall berekening
Gegeven: true top-5 = {A, B, C, D, E}, returned = {A, C, F, G, B}. Bereken recall@5.

**Antwoord:** returned ∩ true = {A, B, C} → recall@5 = 3/5 = 0.6

### Oefening 2: HNSW level verdeling
Met M=16 geldt mL = 1/ln(16) ≈ 0.361. Welk percentage nodes krijgt level ≥ 1?

**Antwoord:** P(level ≥ 1) = P(−ln(U) · mL ≥ 1) = P(U ≤ e^(−1/mL)) = e^(−1/mL)
= e^(−ln(M)) = 1/M = 1/16 = 6.25%. In dit project: ~1.200 van 20.000 nodes op laag 1.

### Oefening 3: IVF nprobe selectie
Je hebt nlist=100 clusters en wilt recall ≥ 0.9. Uit de benchmark weet je dat bij 20k
vectoren en nlist=566 (4·√20000) nprobe=8 geeft recall 0.966. Schets waarom minder clusters
(100) het makkelijker maakt om hoge recall te halen met lage nprobe.

**Antwoord:** Met 100 clusters zijn er gemiddeld 200 vectoren per cluster (vs 35 bij 566).
Grotere clusters betekenen dat de dichtstbijzijnde buren vaker in dezelfde cluster vallen
als de query. Daardoor is een lagere nprobe (bijv. 4-5) voldoende voor recall 0.9. De
tradeoff: grotere clusters = meer vectoren te scannen per cluster = lagere QPS.

## 13. Extensies

### Filtered search
Twee strategieën voor metadata-filteren:
- **Pre-filter**: sluit vectoren uit vóór de afstandsberekening (snel bij lage selectiviteit)
- **Post-filter**: zoek met over-fetch, filter daarna (hogere recall voor HNSW)

Bij HNSW verstoort pre-filteren de graph-connectiviteit: recall daalt van 0.993 naar 0.938
bij 10% selectiviteit. Post-filter houdt recall > 0.99 bij alle selectiviteiten.

### Product Quantisation (PQ)
Comprimeert vectoren door ze op te splitsen in M sub-vectoren, elk gecodeerd als 1 byte
via geleerde codebooks. ADC (Asymmetric Distance Computation) houdt de query in volledige
precisie en zoekt via lookup-tabellen.

Bij M=32, K=256 op 64-D data: 0.862 recall@10 bij 5.7× compressie. PQ alleen is te lossy
voor hoge recall; in de praktijk gecombineerd met IVF of HNSW re-ranking.

### Tombstone deletes
Verwijderde vectoren worden gemarkeerd maar niet fysiek verwijderd. HNSW-links blijven
intact (voor connectiviteit). Recall degradeert geleidelijk:
- 50% verwijderd: recall 0.946 (slechts 2.2% verlies)
- 80% verwijderd: recall 0.765 (klif — compactie nodig)

## 14. Kernbegrippen

| Term | Betekenis |
|------|-----------|
| recall@k | Fractie van de echte top-k buren die gevonden worden |
| QPS | Queries per seconde (single-threaded) |
| p95 latency | 95% van de queries is sneller dan dit |
| ef_search | Beam width tijdens HNSW query |
| M | Max verbindingen per node per laag |
| nprobe | Aantal clusters te doorzoeken bij IVF |
| nlist | Totaal aantal clusters bij IVF |
| centroïde | Gemiddelde vector van een cluster |
| inverted list | Lijst van vector-indices per cluster |
| CSR | Compressed Sparse Row — compacte graph-opslag |
| ground truth | Correcte antwoorden berekend door exhaustive search |
| ADC | Asymmetric Distance Computation — PQ met ongecomprimeerde query |
| tombstone | Logische delete-markering zonder fysieke verwijdering |
| compactie | Herbouw van een index om tombstones te verwijderen |

## 15. Cheat sheet (1 pagina)

```
VECTOR SEARCH FROM SCRATCH — CHEAT SHEET

DRIE INDEXTYPEN
  Flat:  exact, O(n·d) per query, recall = 1.0 altijd
  HNSW:  gelaagde proximity graph, O(log n) query
         params: M (links), ef_construction (build), ef_search (query)
  IVF:   k-means clustering, scan nprobe van nlist clusters
         params: nlist (clusters), nprobe (scan width)

AFSTANDEN
  L2:      Σ(aᵢ-bᵢ)²  (squared intern, sqrt bij output)
  Angular: 1 - dot(â,b̂) (na L2-normalisatie)
  IP:      -dot(a,b)

HNSW FLOW
  Insert: level trekken → greedy descent → beam search per laag → links leggen
  Search: greedy descent (bovenste lagen) → beam search laag 0 → top k

KERNGETALLEN (Fashion-MNIST 20k, 784-D, M=16, ef_construction=100)
  Heuristic ef=40:  recall 0.997, 813 QPS, build 131s
  Simple ef=40:     recall 0.965, 818 QPS, build 345s
  hnswlib ef=40:    recall 0.998, 2792 QPS, build 15s  → 3-4× sneller
  IVF nprobe=8:     recall 0.966, 407 QPS, build 202s
  Flat:             recall 1.000, 85 QPS

SWEEP (10k Fashion-MNIST, 18 configs)
  Heuristic M=8 bereikt 0.997 recall (simple M=8: 0.952)
  Beste ≥0.99: heuristic M=16 ef_c=50 (1568 QPS, 37s build)
  vs simple M=32 ef_c=100 (1318 QPS, 575s build) → 16× langzamer

KERNGETALLEN (GloVe-25 100k, 25-D, angular)
  Heuristic ef=40:  recall 0.957, 1397 QPS, build 290s
  hnswlib ef=40:    recall 0.953, 13538 QPS, build 14s → ~10× sneller
  IVF nprobe=8:     recall 0.805, 3074 QPS, build 111s

EXTENSIES
  Filtered: post-filter > pre-filter voor HNSW (0.993 vs 0.938)
  PQ:       5.7× compressie, 0.862 recall (ADC)
  Deletes:  tombstone cliff bij 80% → compactie nodig

DRAAIEN
  uv sync --all-extras
  uv run pytest                                # 105 tests
  scripts/reproduce.sh --quick                 # 92s
  uv run uvicorn vecsearch.service.app:app     # API op :8000
```
