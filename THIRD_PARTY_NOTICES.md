# Third-party materials and release conditions

## CATS / winner-determination instances

The LOCo distributor requests citation of de Andrade et al. (2015). Its WDP page and the downloaded archive did not supply an explicit redistribution license for the benchmark files. Source: https://www.loco.ic.unicamp.br/files/instances/wdp/ . The submission ZIP therefore omits the bid files, price arrays and incidence matrices. restore_cats.py retrieves the original distributor archive and verifies each selected file against its archived SHA-256 before rebuilding the reference inputs. Authors should cite the distributor and assess rights for any later public release of additional materials.

## GOAL

The upstream GOAL code and pretrained checkpoint are not bundled in S1. Full training replay requires https://github.com/naver/goal-co at commit `f9bd6ae5cc540d664f6da908d375a4d45ab82805` and the upstream license. The expected checkpoint hash is recorded in `README.md`.

## OR-Tools and Python libraries

OR-Tools, PyTorch, NumPy, Matplotlib, and their dependencies are not redistributed as binaries in S1. Their respective licenses remain applicable when installed. Exact audit and training package versions are listed separately in `requirements-audit.txt` and `requirements-training.txt`.

## Authors' code and records

The authors license their original code under the MIT License and their original experimental records, generated instances, tables and figures under CC BY 4.0. See LICENSE.md. Third-party rights are governed by the notices above.
