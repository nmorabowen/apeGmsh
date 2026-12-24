### FIXED — a `.ladruno` line-stations read that mixes station sets now warns, and an empty time slice is silent on both formats (#2932)

A force beam recorded with `add_section` over a section that answers no
shear, beside `add("localForce")`, reads `shear_y` at the two `localForce`
end stations and `bending_moment_z` at every section. The MPCO reader warned
`MPCOLineStationSourcesMixed` for this since #2927; the `.ladruno` reader
read it silently. It now warns `LadrunoLineStationSourcesMixed` once per
read, naming each element class, its element ids as the read returns them
(fem ids when a tag map is attached), the station count the component was
read at, and the components the section bucket does record with its station
count. Elements whose sections record the component, and elements with no
section bucket, stay silent. A read with an empty time slice
(`time_slice=slice(0, 0)`) returns no values and no longer warns on either
format.
