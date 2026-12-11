// Joern CPG 查询。只在 joern 可执行文件存在时由 joern_dataflow 调用。
// 参数通过环境变量传入，避免把未校验的 class 名拼进脚本。
@main def exec() = {
  val className = sys.env.getOrElse("LINEAGE_CLASS", "")
  val methodName = sys.env.getOrElse("LINEAGE_METHOD", "")
  if (className.isEmpty) {
    println("PARAM_MISSING class")
  } else {
    val decls = cpg.typeDecl.nameExact(className).l
    if (decls.isEmpty) {
      println("EMPTY " + className)
    } else {
      decls.foreach { decl =>
        println("CLASS " + decl.name + " FILE " + decl.file.name.headOption.getOrElse(""))
        val methods = decl.method.filter(m => methodName.isEmpty || m.name == methodName).l
        if (methods.isEmpty) println("EMPTY_METHOD " + methodName)
        methods.foreach { m =>
          println("METHOD " + m.name)
          m.parameter.foreach(p => println("PARAM " + p.name + " " + p.typeFullName))
          m.local.foreach(l => println("LOCAL " + l.name + " " + l.typeFullName))
          m.assignment.foreach { a =>
            val code = a.code.take(180).replace("\n", " ")
            println("ASSIGN " + code)
          }
        }
      }
    }
  }
}
