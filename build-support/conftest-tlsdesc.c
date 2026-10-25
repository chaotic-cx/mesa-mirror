/*
 * Used by meson.build to check for TLS descriptor support.  Built once as a
 * shared library (CONFTEST_TLSDESC_LIB) and once as a program linked against
 * it, so that the dynamic loader has to process the library's TLSDESC
 * relocation.  A TLS access in the program itself would be relaxed by the
 * linker and could not show missing libc support.
 */
#ifdef CONFTEST_TLSDESC_LIB
/* Not static, so that the compiler cannot fold the access away. */
__thread int conftest_tlsdesc_var = 42;

int conftest_tlsdesc(void)
{
   return conftest_tlsdesc_var;
}
#else
int conftest_tlsdesc(void);

int main(void)
{
   return conftest_tlsdesc() != 42;
}
#endif
