# Count distinct type/K/audit specializations in cuobjdump -sass.
 /Function :/ {
    name = $NF
    active = name ~ /project_(bf16|f32canon)_kernelILi[1-4]ELb[01]E/
    if (active && !seen[name]++) kernels++
    next
}
active && /[[:space:]](STL|LDL)([.[:space:]]|$)/ {
    print "local access in " name, $0
    spills++
}
END {
    printf "RDP kernels %d, local accesses %d\n", kernels, spills
    if (kernels != 16 || spills) exit 1
}
