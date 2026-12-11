# Studiegids: Vector Search from Scratch

*Voorbereiding op technische interviews over dit project.*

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

| # | Beslissing | Waarom |
|---|-----------|--------|
| 1 | Python 3.12 + NumPy | Leesbaar, leerproject, NumPy voor snelle afstanden |
| 2 | Vier testlagen | Unit, fixture, interface, data — elk met eigen scope |
| 3 | Subset-strategie | First-N rule, eigen ground truth voor subsets |
| 4 | Squared L2 intern | Vermijdt onnodige sqrt, ties op index |
| 5 | Python lists voor HNSW | Simpeler dan CSR, CSR alleen voor persistence |
| 6 | Beide selectiemethoden | Vergelijking simple vs heuristic |
| 7 | nlist = 4·√n | Standaard heuristiek (FAISS-documentatie) |
| 8 | Custom benchmark runner | Exact dezelfde parameters voor eigen en referentie |
| 9 | meta.json + arrays.npz | Transparant, versioneerbaar, geen pickle |
| 10 | Service: flat + HNSW | IVF past niet bij insert-as-you-go |
| 11 | Vanilla HTML/CSS/JS site | Geen build stap, geen dependencies |

## 8. Veelgestelde interviewvragen

**V: Leg HNSW uit in één minuut.**
A: HNSW is een gelaagde graph voor approximate nearest neighbour search. Bovenste lagen
hebben weinig nodes en fungeren als snelwegen. De onderste laag verbindt alle nodes dicht
bij elkaar. Een query begint bovenaan (greedy, één kandidaat) en eindigt onderaan (beam
search, ef kandidaten). De tradeoff is ef_search: meer kandidaten = hogere recall, maar
langzamer.

**V: Wat is het verschil tussen simple en heuristic selectie?**
A: Simple houdt de M dichtste buren. Heuristic houdt buren die ook ver van elkaar liggen
— dit vermijdt redundante verbindingen naar dezelfde cluster en bevordert verbindingen
die "reiken" naar andere delen van de ruimte. Resultaat: kortere zoekpaden, hogere recall,
en paradoxaal genoeg een snellere build (minder backtracking).

**V: Waarom niet gewoon FAISS gebruiken?**
A: FAISS is de juiste keuze voor productie. Dit project is een leeroefening om te begrijpen
*hoe* vectordatabases intern werken. Door de algoritmen zelf te implementeren kan ik uitleggen
waarom HNSW werkt, niet alleen hoe je het aanroept.

**V: Hoe zou je dit schalen naar 100M vectoren?**
A: (1) Product quantisation voor geheugenreductie. (2) Sharding over meerdere machines.
(3) Disk-based indexes (DiskANN). (4) GPU voor distance berekeningen. (5) Betere
concurrency (lock-free reads, append-only writes).

**V: Wat zou je anders doen als je opnieuw begon?**
A: (1) Cython voor de graph traversal loop — dat is de bottleneck. (2) CSR arrays direct
in het geheugen in plaats van Python lists. (3) Een streaming API voor de service (SSE).
(4) Multi-threaded benchmark. (5) Meer datasets (SIFT, Deep1M).

## 9. Extensies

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

## 10. Kernbegrippen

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
