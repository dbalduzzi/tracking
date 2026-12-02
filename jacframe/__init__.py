"""jacframe: measuring the frame of a system from its input Jacobians, numerically, for the code of
"Weighing the World".
Modules:
  runtime   one thread, float64 and seeded generators, the strict-cache switch
  frame     Definition 2 for a weight of one variable: the centre (the intrinsic prediction) and
            its wander
  tables    printed tables, medians over finite values and rank statistics
  cache     results cached as JSON and computed in worker processes
  style     the figure style
Importing a module has no side effects; call runtime.configure() first.
"""
