file(READ "${DIR}/manifest.json" manifest)
string(JSON ns GET "${manifest}" namespace)
file(WRITE "${DIR}/alias.h" "namespace ${NAME} = ${ns};\n")
