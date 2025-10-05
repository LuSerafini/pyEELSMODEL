"""
copyright University of Antwerp 2021
author: Jo Verbeeck and Daen Jannis
"""
from pyEELSMODEL.core.component import Component
from pyEELSMODEL.core.parameter import Parameter
from scipy.special import beta
import numpy as np


class JohnsonSU(Component):
    """
    A Johnson's SU component. On Wikipedia and other sources the distribution is given (which is normalized). I replaced the normalizing factor by amplitude A parameter

    Parameters
    ----------
    specshape : Spectrumshape
        The spectrum shape used to model

    A:  float
        Front factor of the Johnson's SU function (note: this is not the actual amplitude)

    xi: float
        The peak position (=mode=centre) of the Johnson's SU function.

    gamma: float
        first degree of freedom of Johnson's SU function.

    delta: float
        second degree of freedom of Johnson's SU function.

    Lambda: float
        second degree of freedom of Johnson's SU function.

    Returns
    -------
    """

    def __init__(self, specshape, A, xi, gamma, delta, Lambda):
        super().__init__(specshape)

        p1 = Parameter('A', A)
        p1.setlinear(True) #this is by default
        p1.setboundaries(0, np.Inf)
        p1.sethasgradient(True)
        self._addparameter(p1)

        p2 = Parameter('xi', xi)
        #p2.setlinear(False) #this is by default
        p2.sethasgradient(True)
        self._addparameter(p2)

        p3 = Parameter('gamma', gamma)
        #p3.setlinear(False) #this is by default
        p3.sethasgradient(True)
        self._addparameter(p3)

        p4 = Parameter('delta', delta)
        #p4.setlinear(False) #this is by default
        p4.setboundaries(0, np.Inf)
        p4.sethasgradient(True)
        self._addparameter(p4)

        p5 = Parameter('Lambda', Lambda)
        #p5.setlinear(False) #this is by default
        p5.setboundaries(0, np.Inf)
        p5.sethasgradient(True)
        self._addparameter(p5)

        self._setname('JohnsonSU')

    def calculate(self):
        p1 = self.parameters[0]
        p2 = self.parameters[1]
        p3 = self.parameters[2]
        p4 = self.parameters[3]
        p5 = self.parameters[4]
        if p1.ischanged() or p2.ischanged() or p3.ischanged() or p4.ischanged() or p5.ischanged():
            A = p1.getvalue()
            xi = p2.getvalue()
            gamma = p3.getvalue()
            delta = p4.getvalue()
            Lambda = p5.getvalue()
            self.data = self.JohnsonSU_function(A, xi, gamma, delta, Lambda)
        self.setunchanged()  # put parameters to unchanged

    def JohnsonSU_function(self, A, xi, gamma, delta, Lambda):
        return A / (np.sqrt(((self.energy_axis-xi)/Lambda)**2+1)) * np.exp(-0.5*(gamma+delta*(np.arcsinh((self.energy_axis-xi)/Lambda)))**2)

    def getgradient(self, parameter):
        p1 = self.parameters[0]
        p2 = self.parameters[1]
        p3 = self.parameters[2]
        p4 = self.parameters[3]
        p5 = self.parameters[4]
        A = p1.getvalue()
        xi = p2.getvalue()
        gamma = p3.getvalue()
        delta = p4.getvalue()
        Lambda = p5.getvalue()
        en = self.energy_axis

        if parameter == p1:
            self.gradient[0] = self.JohnsonSU_function(1,xi,gamma,delta,Lambda)
            return self.gradient[0]
        if parameter == p2:
            self.gradient[1] = self.JohnsonSU_function(A,xi,gamma,delta,Lambda)* \
            ( delta/Lambda * (gamma+delta*np.arcsinh( (self.energy_axis-xi)/Lambda ) ) / (np.sqrt(1+ ( (self.energy_axis-xi)/Lambda  )**2  ) )  +  (self.energy_axis-xi) / ( Lambda**2 + (self.energy_axis-xi)**2 ) )
            return self.gradient[1]
        if parameter == p3:
            self.gradient[2] = - self.JohnsonSU_function(A,xi,gamma,delta,Lambda) * (gamma + delta*np.arcsinh( (self.energy_axis-xi)/Lambda  ))
            return self.gradient[2]
        if parameter == p4:
            self.gradient[3] = - self.JohnsonSU_function(A,xi,gamma,delta,Lambda) * ( gamma + delta*np.arcsinh(  (self.energy_axis-xi) / Lambda )) * np.arcsinh(  (self.energy_axis-xi) / Lambda)
            return self.gradient[3]
        if parameter == p5:
            self.gradient[4] =  self.JohnsonSU_function(A,xi,gamma,delta,Lambda) * \
                ( ( (gamma+delta*np.arcsinh((self.energy_axis-xi)/Lambda ))*delta*(self.energy_axis-xi)    ) / (Lambda**2*np.sqrt(((self.energy_axis-xi)/Lambda)**2  +1) )  +  (self.energy_axis-xi)**2 / (Lambda*(self.energy_axis-xi)**2+Lambda**3)           )
            return self.gradient[4]

        return None
