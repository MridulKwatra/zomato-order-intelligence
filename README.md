\# Zomato Order Intelligence Platform (synthetic capstone)



A reproducible system for delivery-time estimation, cancellation-risk prediction, customer

segmentation, anomaly detection, restaurant recommendation and a support assistant. All data

is synthetic and produced by `data/generate\_data.py` (seed 2026). Local Python on my PC cannot

load scikit-learn (blocked by a security policy), so scripts that need it were run on a free

Google Colab CPU runtime; versions are pinned in `requirements.txt`.



\## Reproduce (run from the repository root)



```

python data/generate\_data.py

PYTHONPATH=. python scripts/partA\_clean\_and\_audit.py      # prints cleaned rows: 11960

PYTHONPATH=. python scripts/partA\_explore\_and\_tests.py    # prints NumPy/pandas max abs diff and the test table

python tests/check\_partA.py                               # prints PASS/FAIL for the Part A outputs

```



More commands are added as each Part is completed.



\## Data dictionary: orders.csv (raw, deliberately dirty)



| Column | Meaning |

|---|---|

| order\_id | Order identifier |

| customer\_id | Joins to customers.csv |

| restaurant\_id | Joins to restaurants.csv |

| order\_ts | Order time as text, in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM) |

| city | City, with inconsistent case, stray spaces and the spelling "Bangalore" |

| items | Number of items |

| order\_value\_inr | Basket value in Indian Rupees; some rows are text such as INR 1,240 |

| distance\_km | Restaurant-to-customer distance |

| prep\_time\_min | Kitchen preparation time |

| rider\_load | Orders already assigned to the rider |

| weather | clear, rain, heavy\_rain, or the text NA |

| payment\_mode | upi, card, cod or wallet |

| promo\_used | 1 if a promo code was used, else 0 |

| delivery\_time\_min | Target for the ETA model (Part B, Stage 1) |

| cancelled | 1 if the order was cancelled; target for the cancellation model (Stage 2) |

| refund\_issued | 1 if a refund was issued; recorded after the order outcome |



\## Other data files



\- `restaurants.csv`: restaurant\_id, cuisine, rating, avg\_prep\_min, price\_tier (1 to 3).

\- `customers.csv`: customer\_id, city, monthly\_orders, avg\_order\_value\_inr, promo\_share, late\_night\_share (three hidden behavioural segments, used in Part C).

\- `interactions.csv`: user\_id, restaurant\_id, rating (1 to 5); a separate rating panel whose user\_id is not the customer\_id of customers.csv.

\- `tickets.csv`: ticket\_id, text, category (delivery\_delay, refund, wrong\_item, payment\_failure, food\_quality, account).

\- `help\_center.json`: 18 policy documents (doc\_id, text).

\- `golden\_set.json`: 16 questions with the expected\_doc\_id that answers each.

\- `anomaly\_truth.csv`: order\_id of the 120 orders with an injected abnormal basket; used only to score anomaly detectors in Part C.

\- `train.csv`, `test.csv`: stratified 80/20 split of the cleaned orders (seed 42) with the is\_value\_outlier flag; missing values kept.

\- `train\_imputed.csv`, `test\_imputed.csv`: the same split with training-set medians and mode applied to both.

