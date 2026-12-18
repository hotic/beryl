# Generates a C++ header embedding the preprocessed MSL 3.1 source (bga_abi.h inlined into beryl_bga.metal).
file(READ "${ABI_HEADER}" ABI_SRC)
file(READ "${SHADER_SOURCE}" MSL_SRC)

string(REPLACE "#include \"beryl_metal/bga_abi.h\"" "${ABI_SRC}" COMBINED_MSL "${MSL_SRC}")

# Use a unique raw string delimiter guaranteed not to appear in MSL source.
set(OUT_CONTENT "#pragma once\n\nnamespace beryl::metal::detail {\ninline constexpr char kEmbeddedBerylMsl[] = R\"BERYL_MSL_END(\n${COMBINED_MSL}\n)BERYL_MSL_END\";\n} // namespace beryl::metal::detail\n")

file(WRITE "${OUTPUT_HEADER}" "${OUT_CONTENT}")
