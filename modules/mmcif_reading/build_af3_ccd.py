"""
build_af3_ccd.py

This script processes a Crystallographic Information File (CIF) containing CCD (Chemical Component Dictionary) data 
and filters out components that lack bond information. The resulting CIF file is formatted to be accessible for 
AlphaFold3 (AF3) or other tools like HF3 that require bond information for their processing pipelines.

The original CCD file (e.g., components_pretzel.cif) may contain entries without bond information, which can cause 
issues in downstream applications like AF3 or HF3. This script ensures that only components with bond information 
are retained, creating a cleaner and more usable CIF file.

Usage:
The script takes two arguments:
1. Input CIF file path (ccd_in): The path to the original CCD file.
2. Output CIF file path (ccd_out): The path where the filtered CCD file will be saved.

Example:
    python build_af3_ccd.py /path/to/input.cif /path/to/output.cif
"""

import gemmi
import sys

def main():
    if len(sys.argv) != 3:
        print("Usage: python build_af3_ccd.py <input_cif_path> <output_cif_path>")
        sys.exit(1)

    ccd_in = sys.argv[1]
    ccd_out = sys.argv[2]

    try:
        doc = gemmi.cif.read(ccd_in)
    except Exception as e:
        print(f"Error reading input CIF file '{ccd_in}': {e}")
        sys.exit(1)

    kept = 0
    skipped = 0
    out = gemmi.cif.Document()

    for block in doc:
        # Remove blocks without this specific loop, because it breaks AF3
        has_bonds = len(block.find_loop("_chem_comp_bond.atom_id_1")) > 0
        if has_bonds:
            out.add_copied_block(block)
            kept += 1
        else:
            skipped += 1

    try:
        out.write_file(ccd_out)
        print(f"Kept {kept}, skipped {skipped} bond-less components -> {ccd_out}")
    except Exception as e:
        print(f"Error writing output CIF file '{ccd_out}': {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()