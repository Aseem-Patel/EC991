# EC991 Topics in Macroeconomics

University of Essex, Department of Economics, Autumn Term 2026.

This repository holds the course materials: lecture slides, lab slides, notebooks and code. Every lab comes in Julia and in Python. Announcements are on Moodle; problem sets are handed in through GitHub (see [Problem sets](#problem-sets)).

| | |
| --- | --- |
| Lecturer | Aseem Patel, [aseem.patel@essex.ac.uk](mailto:aseem.patel@essex.ac.uk) |
| Office | 3.310A |
| Academic support hours | Wednesdays, 13:00–15:00, in person or on Zoom. Please email beforehand. |
| Module outline | [PDF](syllabus/EC991_Module_Outline.pdf) |

## Schedule

| Week | Lecture | | Lab |
| --- | --- | --- | --- |
| 1 | Motivation – Household Heterogeneity | [Slides](week01/lecture/week01_motivation.pdf) | Introduction and Computing Toolkit<br>[Slides](week01/lab/week01_tutorial_slides.pdf) · [Setup guide](https://aseem-patel.github.io/EC991/setup/week01_tutorial.html) · [Pluto notebook](week01/lab/week01_julia_basics.jl) · Python: [Jupyter notebook](week01/lab/week01_python_basics.ipynb), [script](week01/lab/week01_python_basics.py) |
| 2 | The Consumption–Savings Problem | [Slides](week02/lecture/week02_consumption_savings.pdf) | Dynamic Programming and Value Function Iteration<br>[Slides](week02/lab/week02_lab_deterministic_vfi.pdf) · [Code guide](https://aseem-patel.github.io/EC991/week02/lab/week02_code_guide.html) · [Pluto notebook](week02/lab/week02_lab.jl) · [Code package](week02/lab/EC991Week2) · Standalone notebooks: [infinite horizon (VFI)](week02/lab/week02_vfi_standalone.jl), [finite horizon (backward induction)](week02/lab/week02_backward_induction_standalone.jl) · Interactive pages: [VFI on a grid](https://aseem-patel.github.io/EC991/week02/lab/week02_vfi_on_a_grid.html), [backward induction on a grid](https://aseem-patel.github.io/EC991/week02/lab/week02_backward_induction_on_a_grid.html)<br>Python: [Jupyter notebook](week02/lab/week02_lab.ipynb) · [Code package](week02/lab/EC991Week2Py) · Standalone notebooks: [infinite horizon (VFI)](week02/lab/week02_vfi_standalone.ipynb), [finite horizon (backward induction)](week02/lab/week02_backward_induction_standalone.ipynb) |
| 3 | The Aiyagari Model | [Slides](week03/lecture/week03_aiyagari_model.pdf) | Solving Aiyagari, Part 1<br>[Slides](week03/lab/week03_solving_aiyagari_part1.pdf) · [Code guide](https://aseem-patel.github.io/EC991/week03/lab/week03_code_guide.html) · [Pluto notebook](week03/lab/week03_lab.jl) · [Code package](week03/lab/EC991Week3)<br>Python: [Jupyter notebook](week03/lab/week03_lab.ipynb) · [Code package](week03/lab/EC991Week3Py) |
| 4 | Computing the Aiyagari Equilibrium | [Slides](week04/lecture/week04_aiyagari_equilibrium.pdf) | Solving Aiyagari, Part 2<br>[Code guide](https://aseem-patel.github.io/EC991/week04/lab/week04_code_guide.html) · [Pluto notebook](week04/lab/week04_lab.jl) · [Code package](week04/lab/EC991Week4)<br>Python: [Jupyter notebook](week04/lab/week04_lab.ipynb) · [Code package](week04/lab/EC991Week4Py) |
| 5 | Firm Dynamics: the Hopenhayn Model | [Slides](week05/lecture/week05_hopenhayn.pdf) | Solving Hopenhayn<br>[Slides](week05/lab/week05_solving_hopenhayn.pdf) · [Code guide](https://aseem-patel.github.io/EC991/week05/lab/week05_code_guide.html) · [Pluto notebook](week05/lab/week05_lab.jl) · [Code package](week05/lab/EC991Week5)<br>Python: [Jupyter notebook](week05/lab/week05_lab.ipynb) · [Code package](week05/lab/EC991Week5Py) |
| 6 | Market Power and Misallocation | [Slides](week06/lecture/week06_market_power.pdf) | Firing Costs: Hopenhayn and Rogerson<br>[Slides](week06/lab/week06_hopenhayn_rogerson.pdf) · [Code guide](https://aseem-patel.github.io/EC991/week06/lab/week06_code_guide.html) · [Pluto notebook](week06/lab/week06_lab.jl) · [Code package](week06/lab/EC991Week6) · Standalone notebook: [the Atkeson and Burstein model](week06/lab/week06_atkeson_burstein.jl)<br>Python: [Jupyter notebook](week06/lab/week06_lab.ipynb) · [Code package](week06/lab/EC991Week6Py) · Standalone notebook: [the Atkeson and Burstein model](week06/lab/week06_atkeson_burstein.ipynb) |
| 7 | Aggregate Shocks and Transition Dynamics | [Slides](week07/lecture/week07_aggregate_shocks_transitions.pdf) | Krusell–Smith and MIT Shocks<br>[Code guide](https://aseem-patel.github.io/EC991/week07/lab/week07_code_guide.html) · [Pluto notebook](week07/lab/week07_lab.jl) · [Code package](week07/lab/EC991Week7)<br>Python: [Jupyter notebook](week07/lab/week07_lab.ipynb) · [Code package](week07/lab/EC991Week7Py) |
| 8 | Sequence-Space Jacobians and Continuous Time | [Slides](week08/lecture/week08_ssj_continuous_time.pdf) | Sequence-Space Jacobians and the HJB Equation<br>[Code guide](https://aseem-patel.github.io/EC991/week08/lab/week08_code_guide.html) · [Pluto notebook](week08/lab/week08_lab.jl) · [Code package](week08/lab/EC991Week8)<br>Python: [Jupyter notebook](week08/lab/week08_lab.ipynb) · [Code package](week08/lab/EC991Week8Py) |
| 9 | Heterogeneous Agents in Continuous Time | [Slides](week09/lecture/week09_continuous_time_ha.pdf) | Diffusions and the Huggett Model in Continuous Time<br>[Code guide](https://aseem-patel.github.io/EC991/week09/lab/week09_code_guide.html) · [Pluto notebook](week09/lab/week09_lab.jl) · [Code package](week09/lab/EC991Week9)<br>Python: [Jupyter notebook](week09/lab/week09_lab.ipynb) · [Code package](week09/lab/EC991Week9Py) |
| 10 | Growth through Creative Destruction | [Slides](week10/lecture/week10_creative_destruction.pdf) | Simulating Aghion–Howitt and Klette–Kortum<br>[Code guide](https://aseem-patel.github.io/EC991/week10/lab/week10_code_guide.html) · [Klette–Kortum notes](https://aseem-patel.github.io/EC991/week10/lab/week10_klette_kortum.html) · [Pluto notebook](week10/lab/week10_lab.jl) · [Code package](week10/lab/EC991Week10)<br>Python: [Jupyter notebook](week10/lab/week10_lab.ipynb) · [Code package](week10/lab/EC991Week10Py) |

## Problem sets

| Problem set | Deadline | |
| --- | --- | --- |
| 1 | Friday 18 December 2026, 12:00 (UK time) | [Problem set](problem-sets/ps1.pdf) |

You hand in your report and code through a private GitHub repository, not Moodle. You will receive an email invitation to it: accept it, then follow the repository's `README.md`. At the deadline the repository becomes read-only, and what is on GitHub then is your submission.

## Getting started

Follow the [setup guide](https://aseem-patel.github.io/EC991/setup/week01_tutorial.html) from the week 1 lab. It installs Julia, VS Code, Git and Pluto, and walks you through your first GitHub repository. In short, once Julia and Git are installed:

```bash
git clone https://github.com/Aseem-Patel/EC991.git
cd EC991
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. setup/week01_check.jl
```

Every line of the last command should print `PASS`.

To open a notebook, start Pluto from the same folder:

```bash
julia --project=. -e 'using Pluto; Pluto.run()'
```

Then paste the notebook's path, for example `week01/lab/week01_julia_basics.jl`, into the *Open a notebook* box.

### Python

The Python versions of the labs follow the Julia ones function by function and give the same numbers, up to the random draws in the simulations. With Python installed, from the `EC991` folder (on a Mac, type `python3` instead of `python`):

```bash
python -m pip install -r requirements.txt
python -m jupyter lab
```

Then open a notebook, for example `week02/lab/week02_lab.ipynb`. It loads the code package from the folder next to it, so keep the two together if you copy them.

## Each week

Update your copy before each lecture and lab:

```bash
cd EC991
git pull
```

Do not edit files inside this repository. Copy what you want to work on into your own repository (`ec991-work` in the setup guide) and edit it there. If you edit files here, `git pull` will run into conflicts with the next update.

## Questions

For problems with setup or with the code in this repository, open an [issue](https://github.com/Aseem-Patel/EC991/issues). For anything about your own work, email me or come to the support hours.

## Acknowledgements

The content of this course builds on the lecture notes of [Tomás R. Martinez](https://tomasrm.github.io/), [Chris Edmond](https://www.chrisedmond.net/), [Benjamin Moll](https://benjaminmoll.com/) and [Antonin Bergeaud](https://sites.google.com/site/abergeaudeco/pse). All errors are mine.

## Licence

Slides and documents: [CC BY-NC-SA 4.0](LICENSE). Code: [MIT](LICENSE-CODE).
