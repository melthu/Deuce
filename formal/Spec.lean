import Deuce.Rounds
open Deuce Round

/-! Prints the proved ladder as JSON (`formal/spec.json`), which
`tests/test_formal_spec.py` compares with the Python tables. -/

def quote (s : String) : String := "\"" ++ s ++ "\""
def strList (xs : List String) : String := "[" ++ ", ".intercalate (xs.map quote) ++ "]"

def main : IO Unit := do
  let ranks := knockout.map fun r => s!"{quote r.name}: {r.rank}"
  let ladders := (List.range 6).map fun i =>
    s!"\"{i + 1}\": {strList ((ladder (i + 1)).map name)}"
  IO.println "{"
  IO.println s!"  \"knockout\": {strList (knockout.map name)},"
  IO.println ("  \"rank\": {" ++ ", ".intercalate ranks ++ "},")
  IO.println ("  \"ladders\": {\n    " ++ ",\n    ".intercalate ladders ++ "\n  }")
  IO.println "}"
