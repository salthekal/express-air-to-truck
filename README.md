# Plane or truck? Express network design at DHL's Cincinnati hub

**Salman Aboud** · December 2026 · Python, PuLP, HiGHS, CBC, simulated annealing, particle swarm, NetworkX, pandas · real US cargo flight data

## The question
Express carriers are taking planes out of short lanes. DHL calls it "air-to-truck" in its [March 2026 investor presentation](https://group.dhl.com/content/dam/deutschepostdhl/en/media-center/investors/documents/presentations/2026/DHL-Group-March-2026-Roadshow-Presentation.pdf). **Which lanes should move, how much does it save, and what does it cost in transit time?**

This is an independent study on public data. It is not made with or for DHL.

## Data (all real, all public)
- **Flights:** BTS T-100 segments, January to September 2025, for two airlines that fly for DHL from Cincinnati: ABX Air (Boeing 767) and Kalitta Charters II (Boeing 737). 23 US gateways, 11,513 flights, tonnes and payload per lane and month. **On average the planes used 55% of their payload.**
- **Aircraft cost and fuel:** BTS Form 41 (P-5.2, P-12A): $5,340 per hour without fuel for a 767 (ABX Air), $2,830 for a 737 (Sun Country, the lowest reported, so trucks are not flattered).
- **Trucks:** $2.336 per mile (ATRI, 2025 average).
- **Road distances:** shortest paths on the Natural Earth road network.

## Result
With trucks allowed on legs of up to 8 hours:

- **Four lanes move to the road: Nashville, Chicago, St. Louis and Milwaukee.** Philadelphia joins the New York plane by truck. The other 18 gateways keep their planes.
- **Those four lanes cost 76% less by truck** ($17,220 a day against $70,826).
- **The whole network costs 4.3% less, about $58,000 a day,** with 126 tonnes less CO2 a day, against the best plan that uses only planes.
- **If the aircraft contracts can't be reduced and only fuel is saved, it is still worth $13,500 a day.**

![Plan](outputs/plan_map.png)

**The real decision is time.** A truck to these cities takes 5.6 to 7.3 hours where the plane takes about 1.2, so freight arrives 4 to 6 hours later. The chart prices that choice: allowing 10 hours instead of 8 more than doubles the saving, because Baltimore, Memphis, Cedar Rapids and Atlanta can move too.

![Hours](outputs/hours.png)

The four lanes stay the same if trucks cost 50% more, hold 8 or 12 tonnes, volumes peak 50% above average, or 737 hours cost twice as much. If trucks average 45 mph instead of 52, Milwaukee goes back to the plane.

## Method
1. **Service network design as set partitioning.** Every gateway gets exactly one option: own plane, a plane shared with a neighbour, a direct truck, a truck shared by two gateways, or a feeder truck to a neighbour's plane. The option stays fixed for all nine months; the number of planes and trucks follows each month's volume with a 20% daily peak.
2. **Exact solution:** MILP in PuLP with HiGHS, repeated with CBC.
3. **Two metaheuristics:** simulated annealing that forces a random option into the plan and repairs the gateways it displaces, and a particle swarm where every particle gives each shared option a priority and learns from the best plans found so far.
4. **Scale test** on the UPS hub in Louisville and the FedEx hub in Memphis (average of 5 runs):

| Network | Gateways | Options | HiGHS | Annealing | Gap to optimum | Swarm | Gap to optimum |
|---|---|---|---|---|---|---|---|
| Cincinnati (DHL partners) | 23 | 33 | 0.001 s | 0.07 s | 0% | 0.02 s | 0% |
| Louisville (UPS) | 91 | 147 | 0.005 s | 0.17 s | 0% | 0.08 s | 0% |
| Memphis (FedEx) | 112 | 208 | 0.006 s | 0.16 s | 0.01% | 0.13 s | 0.02% |
| Memphis, wider search | 112 | 1,196 | 0.03 s | 0.69 s | 0.09% | 1.08 s | 0.52% |

**For this problem the exact solver wins:** it is faster and proves the optimum. The swarm is quicker than annealing on small networks and falls behind as the options grow. Both are checks here; they would earn their place with rules that don't fit a linear model or far more options.

5. **Ask in plain English:** `python -m air_to_truck.ask "What if trucks may drive 10 hours and volume drops 10%?"` Claude only turns the question into settings, inside fixed limits; the optimizer produces every number. Without an API key a small rule-based reader is used.

## Checks
- With no peak margin, the model prices the all-plane network within 4% of the flights really flown.
- The solver, the annealing and the swarm match brute force on small random networks (`pytest`, 12 tests).

## Limits
- T-100 doesn't name the customer of each flight. These two airlines fly for DHL at Cincinnati, but some flights may be for others.
- Kalitta Charters II reports no flights after September 2025, so the study covers nine months.
- Sort times and delivery promises are not public. The hour limit stands in for them, and it is the first thing to replace with real cut-off times.
- Truck capacity (10 t, because express freight fills a trailer by volume), truck speed (52 mph) and the 20% peak are assumptions; the sensitivity runs show their effect.
- Block times are estimated from distance, because some airlines misreport them.
- Trucks are costed as round trips; loading, landing fees and tolls beyond the average are left out.

## Run
```
pip install -r requirements.txt
python -m air_to_truck.download
python -m air_to_truck.run
python -m air_to_truck.charts
pytest -q
```
Built with AI coding tools; results checked against brute force, a second solver and the flights really flown.
