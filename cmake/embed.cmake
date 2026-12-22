# Writes ${OUTPUT}, a header holding the text of ${INPUT} as a string constant. The kernels are compiled
# when the program starts, which needs no Xcode.
file(READ "${INPUT}" source)
file(WRITE "${OUTPUT}" "#pragma once\nnamespace tinyinfer {\ninline constexpr const char* ${NAME} = R\"metal(${source})metal\";\n}\n")
